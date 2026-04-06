"""
Voxtral Bridge — FastAPI server bridging Electron to vLLM-Omni for TTS and STT.

Endpoints:
  GET  /healthz                    Health check
  POST /v1/audio/speech            TTS (streams audio chunks)
  POST /v1/audio/transcriptions    STT (accepts audio file, returns text)
  GET  /v1/voices                  List available voices
  POST /v1/voices/clone            Upload reference audio for voice cloning
  DELETE /v1/voices/{voice_id}     Delete a custom voice

Requires vLLM-Omni >= 0.18.0 running as a subprocess for TTS inference.
"""

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_PORT = 8200
VLLM_INTERNAL_PORT = 8101
TTS_MODEL = "mistralai/Voxtral-4B-TTS-2603"
STT_MODEL = "mistralai/Voxtral-Transcribe-0825"

VOICES_DIR = Path.home() / ".cache" / "openwhispr" / "voxtral-voices"
VOICES_DIR.mkdir(parents=True, exist_ok=True)

BUILTIN_VOICES = [
    {"id": "allison", "name": "Allison", "isCustom": False},
    {"id": "jessica", "name": "Jessica", "isCustom": False},
    {"id": "emma", "name": "Emma", "isCustom": False},
    {"id": "michael", "name": "Michael", "isCustom": False},
    {"id": "james", "name": "James", "isCustom": False},
]

logger = logging.getLogger("voxtral-bridge")

# ---------------------------------------------------------------------------
# vLLM-Omni subprocess management
# ---------------------------------------------------------------------------

vllm_process: Optional[subprocess.Popen] = None
vllm_ready = False


async def start_vllm_server() -> bool:
    """Start the vLLM-Omni server as a subprocess for TTS inference."""
    global vllm_process, vllm_ready

    if vllm_process and vllm_process.poll() is None:
        logger.info("vLLM server already running (pid %d)", vllm_process.pid)
        return True

    logger.info("Starting vLLM-Omni server on port %d with model %s ...", VLLM_INTERNAL_PORT, TTS_MODEL)

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", TTS_MODEL,
        "--port", str(VLLM_INTERNAL_PORT),
        "--dtype", "float16",
        "--host", "127.0.0.1",
    ]

    try:
        vllm_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")},
        )
    except FileNotFoundError:
        logger.error("Failed to start vLLM server — python or vllm not found")
        return False

    # Poll health endpoint until ready (up to 120s for model loading)
    async with httpx.AsyncClient() as client:
        for attempt in range(240):
            if vllm_process.poll() is not None:
                stderr = vllm_process.stderr.read().decode() if vllm_process.stderr else ""
                logger.error("vLLM server exited early: %s", stderr[:500])
                return False
            try:
                resp = await client.get(f"http://127.0.0.1:{VLLM_INTERNAL_PORT}/health")
                if resp.status_code == 200:
                    vllm_ready = True
                    logger.info("vLLM server ready after ~%ds", attempt // 2)
                    return True
            except httpx.ConnectError:
                pass
            await asyncio.sleep(0.5)

    logger.error("vLLM server did not become ready within 120s")
    return False


def stop_vllm_server():
    """Gracefully stop the vLLM subprocess."""
    global vllm_process, vllm_ready
    vllm_ready = False
    if vllm_process and vllm_process.poll() is None:
        logger.info("Stopping vLLM server (pid %d)...", vllm_process.pid)
        vllm_process.terminate()
        try:
            vllm_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("vLLM server did not stop gracefully, killing...")
            vllm_process.kill()
    vllm_process = None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: launch vLLM server.  Shutdown: stop it."""
    success = await start_vllm_server()
    if not success:
        logger.warning("vLLM server failed to start — TTS will be unavailable, STT may still work")
    yield
    stop_vllm_server()


app = FastAPI(title="Voxtral Bridge", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/healthz")
async def healthz():
    return {"status": "ok", "vllm_ready": vllm_ready}


# ---------------------------------------------------------------------------
# TTS — /v1/audio/speech
# ---------------------------------------------------------------------------

class TTSRequest(BaseModel):
    model: str = "voxtral-tts"
    input: str
    voice: str = "allison"
    response_format: str = "wav"
    speed: float = 1.0
    stream: bool = True


@app.post("/v1/audio/speech")
async def text_to_speech(request: TTSRequest):
    """
    Synthesize speech from text via vLLM-Omni.
    Streams audio chunks back for low-latency playback.
    """
    if not vllm_ready:
        raise HTTPException(status_code=503, detail="vLLM TTS server is not ready")

    # Build the request for vLLM-Omni's OpenAI-compatible endpoint
    vllm_url = f"http://127.0.0.1:{VLLM_INTERNAL_PORT}/v1/audio/speech"

    payload = {
        "model": TTS_MODEL,
        "input": request.input,
        "voice": request.voice,
        "response_format": request.response_format,
        "speed": request.speed,
    }

    # Check if using a custom cloned voice — attach reference audio path
    custom_voice_dir = VOICES_DIR / request.voice
    if custom_voice_dir.is_dir():
        reference_path = custom_voice_dir / "reference.wav"
        if reference_path.exists():
            payload["voice"] = str(reference_path)

    if request.stream:
        return await _stream_tts(vllm_url, payload, request.response_format)
    else:
        return await _full_tts(vllm_url, payload, request.response_format)


async def _stream_tts(vllm_url: str, payload: dict, fmt: str):
    """Stream audio chunks from vLLM as they are generated."""
    media_type = "audio/wav" if fmt == "wav" else f"audio/{fmt}"

    async def generate():
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
            async with client.stream("POST", vllm_url, json=payload) as resp:
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    logger.error("vLLM TTS error %d: %s", resp.status_code, error_body[:200])
                    return
                async for chunk in resp.aiter_bytes(chunk_size=4096):
                    yield chunk

    return StreamingResponse(generate(), media_type=media_type)


async def _full_tts(vllm_url: str, payload: dict, fmt: str):
    """Get complete audio buffer from vLLM."""
    media_type = "audio/wav" if fmt == "wav" else f"audio/{fmt}"

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        resp = await client.post(vllm_url, json=payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=f"vLLM TTS error: {resp.text[:200]}")
        return StreamingResponse(iter([resp.content]), media_type=media_type)


# ---------------------------------------------------------------------------
# STT — /v1/audio/transcriptions
# ---------------------------------------------------------------------------

@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: str = Form("voxtral-transcribe"),
):
    """
    Transcribe audio using Voxtral Transcribe via vLLM-Omni.
    Accepts audio file (WAV, WebM, MP3, etc.) and returns text.
    """
    if not vllm_ready:
        raise HTTPException(status_code=503, detail="vLLM server is not ready")

    # Save uploaded file to temp location
    temp_path = Path("/tmp") / f"voxtral-stt-{uuid.uuid4().hex}{_ext(file.filename)}"
    try:
        content = await file.read()
        temp_path.write_bytes(content)

        # Use vLLM-Omni's transcription endpoint
        vllm_url = f"http://127.0.0.1:{VLLM_INTERNAL_PORT}/v1/audio/transcriptions"

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
            files_payload = {"file": (file.filename or "audio.wav", content, file.content_type or "audio/wav")}
            data_payload = {"model": STT_MODEL}
            if language:
                data_payload["language"] = language

            resp = await client.post(vllm_url, files=files_payload, data=data_payload)

            if resp.status_code != 200:
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=f"vLLM STT error: {resp.text[:200]}",
                )

            result = resp.json()
            return {"text": result.get("text", ""), "language": result.get("language")}
    finally:
        temp_path.unlink(missing_ok=True)


def _ext(filename: Optional[str]) -> str:
    if not filename:
        return ".wav"
    return Path(filename).suffix or ".wav"


# ---------------------------------------------------------------------------
# Voice management
# ---------------------------------------------------------------------------

@app.get("/v1/voices")
async def list_voices():
    """List built-in and custom voices."""
    voices = list(BUILTIN_VOICES)

    # Scan custom voice directories
    if VOICES_DIR.exists():
        for voice_dir in sorted(VOICES_DIR.iterdir()):
            if voice_dir.is_dir() and (voice_dir / "reference.wav").exists():
                metadata_path = voice_dir / "metadata.json"
                name = voice_dir.name
                if metadata_path.exists():
                    try:
                        meta = json.loads(metadata_path.read_text())
                        name = meta.get("name", voice_dir.name)
                    except (json.JSONDecodeError, OSError):
                        pass
                voices.append({"id": voice_dir.name, "name": name, "isCustom": True})

    return {"voices": voices}


@app.post("/v1/voices/clone")
async def clone_voice(
    name: str = Form(...),
    file: UploadFile = File(...),
):
    """
    Create a custom voice clone from reference audio (3-25 seconds).
    The reference audio is stored and passed to Voxtral TTS during synthesis.
    """
    content = await file.read()
    duration_estimate = len(content) / (16000 * 2)  # rough estimate for 16kHz 16-bit mono

    if duration_estimate < 2:
        raise HTTPException(status_code=400, detail="Reference audio too short. Minimum 3 seconds required.")
    if duration_estimate > 30:
        raise HTTPException(status_code=400, detail="Reference audio too long. Maximum 25 seconds allowed.")

    voice_id = name.lower().replace(" ", "-").replace("/", "-")
    voice_dir = VOICES_DIR / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)

    # Save reference audio
    ref_path = voice_dir / "reference.wav"
    ref_path.write_bytes(content)

    # Save metadata
    metadata = {"name": name, "created": time.time(), "original_filename": file.filename}
    (voice_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    logger.info("Voice cloned: %s → %s", name, voice_dir)
    return {"success": True, "voice_id": voice_id, "name": name}


@app.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str):
    """Delete a custom voice clone."""
    voice_dir = VOICES_DIR / voice_id
    if not voice_dir.exists() or not voice_dir.is_dir():
        raise HTTPException(status_code=404, detail="Voice not found")

    # Don't allow deleting built-in voices
    if any(v["id"] == voice_id for v in BUILTIN_VOICES):
        raise HTTPException(status_code=400, detail="Cannot delete built-in voice")

    shutil.rmtree(voice_dir)
    logger.info("Voice deleted: %s", voice_id)
    return {"success": True}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Voxtral Bridge Server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--vllm-port", type=int, default=VLLM_INTERNAL_PORT, help="Internal vLLM server port")
    parser.add_argument("--log-level", type=str, default="info", help="Logging level")
    args = parser.parse_args()

    global VLLM_INTERNAL_PORT
    VLLM_INTERNAL_PORT = args.vllm_port

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    logger.info("Starting Voxtral Bridge on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
