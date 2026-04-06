"""
Voxtral Bridge — FastAPI server bridging Electron to vLLM-Omni for TTS and STT.

Supports three model modes (configurable via config.json or CLI):
  - concurrent: Both TTS and STT models loaded simultaneously (>24GB VRAM)
  - swap:       One model at a time, auto-swaps on demand (16GB VRAM)
  - tts_only / stt_only: Load only one model

Endpoints:
  GET  /healthz                    Health check + model status
  GET  /v1/config                  Current runtime config
  PUT  /v1/config                  Update runtime config (hot-reload)
  POST /v1/audio/speech            TTS (streams audio chunks)
  POST /v1/audio/transcriptions    STT (accepts audio file, returns text)
  GET  /v1/voices                  List available voices
  POST /v1/voices/clone            Upload reference audio for voice cloning
  DELETE /v1/voices/{voice_id}     Delete a custom voice
  POST /v1/models/load             Manually load a specific model (tts or stt)
  POST /v1/models/unload           Manually unload a specific model
  GET  /v1/models/status           Current model loading status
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
from typing import Any, Optional

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("voxtral-bridge")

VOICES_DIR = Path.home() / ".cache" / "openwhispr" / "voxtral-voices"
VOICES_DIR.mkdir(parents=True, exist_ok=True)

BUILTIN_VOICES = [
    {"id": "allison", "name": "Allison", "isCustom": False},
    {"id": "jessica", "name": "Jessica", "isCustom": False},
    {"id": "emma", "name": "Emma", "isCustom": False},
    {"id": "michael", "name": "Michael", "isCustom": False},
    {"id": "james", "name": "James", "isCustom": False},
]


# ==========================================================================
# Configuration
# ==========================================================================

class BridgeConfig(BaseModel):
    """All bridge settings. Loaded from config.json, overridden by CLI args."""
    tts_model: str = "mistralai/Voxtral-4B-TTS-2603"
    stt_model: str = "mistralai/Voxtral-Transcribe-0825"
    model_mode: str = Field(default="swap", pattern="^(concurrent|swap|tts_only|stt_only)$")
    dtype: str = "float16"
    gpu_memory_utilization: float = 0.90
    idle_timeout_seconds: int = 30
    max_model_len: Optional[int] = None
    cuda_visible_devices: str = "0"
    vllm_extra_args: list[str] = Field(default_factory=list)
    tts_vllm_port: int = 8101
    stt_vllm_port: int = 8102
    startup_model: str = Field(default="none", pattern="^(tts|stt|none)$")


def load_config(config_path: Optional[str] = None) -> BridgeConfig:
    """Load config from JSON file, ignoring comment keys (// prefixed)."""
    if config_path and Path(config_path).exists():
        raw = json.loads(Path(config_path).read_text())
        # Strip comment keys
        cleaned = {k: v for k, v in raw.items() if not k.startswith("//")}
        return BridgeConfig(**cleaned)
    return BridgeConfig()


# Global config instance — mutated by PUT /v1/config
config = BridgeConfig()


# ==========================================================================
# Model Manager — handles vLLM subprocess lifecycle
# ==========================================================================

class ModelSlot:
    """Manages a single vLLM subprocess for one model."""

    def __init__(self, name: str, model_id: str, port: int):
        self.name = name  # "tts" or "stt"
        self.model_id = model_id
        self.port = port
        self.process: Optional[subprocess.Popen] = None
        self.ready = False
        self.loading = False
        self.last_used: float = 0

    def status(self) -> dict:
        return {
            "name": self.name,
            "model_id": self.model_id,
            "port": self.port,
            "ready": self.ready,
            "loading": self.loading,
            "pid": self.process.pid if self.process and self.process.poll() is None else None,
        }


class ModelManager:
    """
    Manages model loading/unloading based on the configured mode.

    Modes:
      concurrent  — both models stay loaded
      swap        — auto-loads the needed model, unloads the other
      tts_only    — only TTS model
      stt_only    — only STT model
    """

    def __init__(self):
        self.tts = ModelSlot("tts", config.tts_model, config.tts_vllm_port)
        self.stt = ModelSlot("stt", config.stt_model, config.stt_vllm_port)
        self._idle_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    def _build_vllm_cmd(self, slot: ModelSlot) -> list[str]:
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", slot.model_id,
            "--port", str(slot.port),
            "--dtype", config.dtype,
            "--host", "127.0.0.1",
            "--gpu-memory-utilization", str(config.gpu_memory_utilization),
        ]
        if config.max_model_len is not None:
            cmd.extend(["--max-model-len", str(config.max_model_len)])
        cmd.extend(config.vllm_extra_args)
        return cmd

    async def _start_slot(self, slot: ModelSlot) -> bool:
        """Start a vLLM subprocess for the given slot."""
        if slot.ready:
            return True
        if slot.loading:
            # Wait for in-progress load
            while slot.loading:
                await asyncio.sleep(0.5)
            return slot.ready

        slot.loading = True
        cmd = self._build_vllm_cmd(slot)
        logger.info("Starting vLLM for %s (model=%s, port=%d)...", slot.name, slot.model_id, slot.port)
        logger.debug("Command: %s", " ".join(cmd))

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": config.cuda_visible_devices}

        try:
            slot.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        except FileNotFoundError:
            logger.error("Failed to start vLLM for %s — python or vllm not found", slot.name)
            slot.loading = False
            return False

        # Poll health until ready (up to 180s for large model loads)
        async with httpx.AsyncClient() as client:
            for attempt in range(360):
                if slot.process.poll() is not None:
                    stderr = ""
                    if slot.process.stderr:
                        try:
                            stderr = slot.process.stderr.read().decode()[:500]
                        except Exception:
                            pass
                    logger.error("vLLM %s exited during startup: %s", slot.name, stderr)
                    slot.loading = False
                    return False
                try:
                    resp = await client.get(f"http://127.0.0.1:{slot.port}/health")
                    if resp.status_code == 200:
                        slot.ready = True
                        slot.loading = False
                        slot.last_used = time.time()
                        logger.info("vLLM %s ready after ~%ds (model=%s)", slot.name, attempt // 2, slot.model_id)
                        return True
                except httpx.ConnectError:
                    pass
                await asyncio.sleep(0.5)

        logger.error("vLLM %s did not become ready within 180s", slot.name)
        slot.loading = False
        return False

    def _stop_slot(self, slot: ModelSlot):
        """Kill the vLLM subprocess for a slot."""
        slot.ready = False
        slot.loading = False
        if slot.process and slot.process.poll() is None:
            logger.info("Stopping vLLM %s (pid=%d)...", slot.name, slot.process.pid)
            slot.process.terminate()
            try:
                slot.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("vLLM %s did not stop gracefully, killing...", slot.name)
                slot.process.kill()
        slot.process = None

    async def ensure_tts(self) -> bool:
        """Ensure the TTS model is loaded. In swap mode, unloads STT first."""
        async with self._lock:
            if config.model_mode == "stt_only":
                raise HTTPException(status_code=503, detail="TTS is disabled (model_mode=stt_only)")

            if self.tts.ready:
                self.tts.last_used = time.time()
                return True

            if config.model_mode == "swap":
                self._stop_slot(self.stt)

            return await self._start_slot(self.tts)

    async def ensure_stt(self) -> bool:
        """Ensure the STT model is loaded. In swap mode, unloads TTS first."""
        async with self._lock:
            if config.model_mode == "tts_only":
                raise HTTPException(status_code=503, detail="STT is disabled (model_mode=tts_only)")

            if self.stt.ready:
                self.stt.last_used = time.time()
                return True

            if config.model_mode == "swap":
                self._stop_slot(self.tts)

            return await self._start_slot(self.stt)

    async def startup(self):
        """Load models based on config.model_mode and config.startup_model."""
        mode = config.model_mode
        startup = config.startup_model

        if mode == "concurrent":
            logger.info("Concurrent mode: loading both models...")
            tts_ok = await self._start_slot(self.tts)
            stt_ok = await self._start_slot(self.stt)
            if not tts_ok:
                logger.warning("TTS model failed to load")
            if not stt_ok:
                logger.warning("STT model failed to load")
        elif mode == "tts_only":
            await self._start_slot(self.tts)
        elif mode == "stt_only":
            await self._start_slot(self.stt)
        elif mode == "swap":
            if startup == "tts":
                await self._start_slot(self.tts)
            elif startup == "stt":
                await self._start_slot(self.stt)
            else:
                logger.info("Swap mode with startup_model=none — models will load on first request")

    def shutdown(self):
        self._stop_slot(self.tts)
        self._stop_slot(self.stt)

    def apply_config(self, new_config: BridgeConfig):
        """Apply new config values. Model IDs and ports update on next load."""
        self.tts.model_id = new_config.tts_model
        self.tts.port = new_config.tts_vllm_port
        self.stt.model_id = new_config.stt_model
        self.stt.port = new_config.stt_vllm_port

    def status(self) -> dict:
        return {
            "model_mode": config.model_mode,
            "tts": self.tts.status(),
            "stt": self.stt.status(),
        }


# Global model manager
model_manager = ModelManager()


# ==========================================================================
# FastAPI app
# ==========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    await model_manager.startup()
    yield
    model_manager.shutdown()


app = FastAPI(title="Voxtral Bridge", version="2.0.0", lifespan=lifespan)


# --------------------------------------------------------------------------
# Health & Config
# --------------------------------------------------------------------------

@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "model_mode": config.model_mode,
        "tts_ready": model_manager.tts.ready,
        "stt_ready": model_manager.stt.ready,
    }


class ConfigUpdate(BaseModel):
    """Partial config update — only provided fields are changed."""
    tts_model: Optional[str] = None
    stt_model: Optional[str] = None
    model_mode: Optional[str] = None
    dtype: Optional[str] = None
    gpu_memory_utilization: Optional[float] = None
    idle_timeout_seconds: Optional[int] = None
    max_model_len: Optional[int] = None
    cuda_visible_devices: Optional[str] = None
    vllm_extra_args: Optional[list[str]] = None
    tts_vllm_port: Optional[int] = None
    stt_vllm_port: Optional[int] = None
    startup_model: Optional[str] = None


@app.get("/v1/config")
async def get_config():
    return config.model_dump()


@app.put("/v1/config")
async def update_config(update: ConfigUpdate):
    """
    Hot-update configuration. Changes to model IDs take effect on next model
    load. Changes to model_mode take effect immediately (may trigger
    load/unload).
    """
    global config
    current = config.model_dump()
    changes = {k: v for k, v in update.model_dump().items() if v is not None}
    if not changes:
        return {"updated": False, "config": current}

    current.update(changes)
    config = BridgeConfig(**current)
    model_manager.apply_config(config)

    # If model_mode changed, we may need to stop/start models
    if "model_mode" in changes:
        mode = config.model_mode
        if mode == "tts_only" and model_manager.stt.ready:
            model_manager._stop_slot(model_manager.stt)
        elif mode == "stt_only" and model_manager.tts.ready:
            model_manager._stop_slot(model_manager.tts)

    logger.info("Config updated: %s", changes)
    return {"updated": True, "changes": changes, "config": config.model_dump()}


# --------------------------------------------------------------------------
# Model management endpoints
# --------------------------------------------------------------------------

class ModelLoadRequest(BaseModel):
    model: str = Field(pattern="^(tts|stt)$")


@app.post("/v1/models/load")
async def load_model(request: ModelLoadRequest):
    """Manually load a specific model (tts or stt)."""
    if request.model == "tts":
        ok = await model_manager.ensure_tts()
    else:
        ok = await model_manager.ensure_stt()
    return {"success": ok, "status": model_manager.status()}


@app.post("/v1/models/unload")
async def unload_model(request: ModelLoadRequest):
    """Manually unload a specific model."""
    if request.model == "tts":
        model_manager._stop_slot(model_manager.tts)
    else:
        model_manager._stop_slot(model_manager.stt)
    return {"success": True, "status": model_manager.status()}


@app.get("/v1/models/status")
async def models_status():
    return model_manager.status()


# --------------------------------------------------------------------------
# TTS — /v1/audio/speech
# --------------------------------------------------------------------------

class TTSRequest(BaseModel):
    model: str = "voxtral-tts"
    input: str
    voice: str = "allison"
    response_format: str = "wav"
    speed: float = 1.0
    stream: bool = True


@app.post("/v1/audio/speech")
async def text_to_speech(request: TTSRequest):
    """Synthesize speech via vLLM-Omni. Auto-loads TTS model in swap mode."""
    if not await model_manager.ensure_tts():
        raise HTTPException(status_code=503, detail="TTS model failed to load")

    vllm_url = f"http://127.0.0.1:{model_manager.tts.port}/v1/audio/speech"

    payload = {
        "model": config.tts_model,
        "input": request.input,
        "voice": request.voice,
        "response_format": request.response_format,
        "speed": request.speed,
    }

    # Custom voice — use reference audio path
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
    media_type = "audio/wav" if fmt == "wav" else f"audio/{fmt}"

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        resp = await client.post(vllm_url, json=payload)
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=f"vLLM TTS error: {resp.text[:200]}")
        return StreamingResponse(iter([resp.content]), media_type=media_type)


# --------------------------------------------------------------------------
# STT — /v1/audio/transcriptions
# --------------------------------------------------------------------------

@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: str = Form("voxtral-transcribe"),
):
    """Transcribe audio via Voxtral Transcribe. Auto-loads STT model in swap mode."""
    if not await model_manager.ensure_stt():
        raise HTTPException(status_code=503, detail="STT model failed to load")

    temp_path = Path("/tmp") / f"voxtral-stt-{uuid.uuid4().hex}{_ext(file.filename)}"
    try:
        content = await file.read()
        temp_path.write_bytes(content)

        vllm_url = f"http://127.0.0.1:{model_manager.stt.port}/v1/audio/transcriptions"

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
            files_payload = {"file": (file.filename or "audio.wav", content, file.content_type or "audio/wav")}
            data_payload = {"model": config.stt_model}
            if language:
                data_payload["language"] = language

            resp = await client.post(vllm_url, files=files_payload, data=data_payload)

            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=f"vLLM STT error: {resp.text[:200]}")

            result = resp.json()
            return {"text": result.get("text", ""), "language": result.get("language")}
    finally:
        temp_path.unlink(missing_ok=True)


def _ext(filename: Optional[str]) -> str:
    if not filename:
        return ".wav"
    return Path(filename).suffix or ".wav"


# --------------------------------------------------------------------------
# Voice management
# --------------------------------------------------------------------------

@app.get("/v1/voices")
async def list_voices():
    voices = list(BUILTIN_VOICES)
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
async def clone_voice(name: str = Form(...), file: UploadFile = File(...)):
    content = await file.read()
    duration_estimate = len(content) / (16000 * 2)

    if duration_estimate < 2:
        raise HTTPException(status_code=400, detail="Reference audio too short. Minimum 3 seconds required.")
    if duration_estimate > 30:
        raise HTTPException(status_code=400, detail="Reference audio too long. Maximum 25 seconds allowed.")

    voice_id = name.lower().replace(" ", "-").replace("/", "-")
    voice_dir = VOICES_DIR / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)

    ref_path = voice_dir / "reference.wav"
    ref_path.write_bytes(content)

    metadata = {"name": name, "created": time.time(), "original_filename": file.filename}
    (voice_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    logger.info("Voice cloned: %s -> %s", name, voice_dir)
    return {"success": True, "voice_id": voice_id, "name": name}


@app.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str):
    voice_dir = VOICES_DIR / voice_id
    if not voice_dir.exists() or not voice_dir.is_dir():
        raise HTTPException(status_code=404, detail="Voice not found")
    if any(v["id"] == voice_id for v in BUILTIN_VOICES):
        raise HTTPException(status_code=400, detail="Cannot delete built-in voice")
    shutil.rmtree(voice_dir)
    logger.info("Voice deleted: %s", voice_id)
    return {"success": True}


# ==========================================================================
# CLI entry point
# ==========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Voxtral Bridge Server — configurable TTS/STT bridge for vLLM-Omni",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Model modes:
  concurrent   Both TTS and STT loaded simultaneously (>24GB VRAM)
  swap         Auto-swap: loads one model at a time (16GB VRAM)
  tts_only     Only TTS model loaded
  stt_only     Only STT model loaded

Examples:
  python server.py --port 8200
  python server.py --model-mode concurrent --dtype bfloat16
  python server.py --tts-model path/to/local/model --model-mode tts_only
  python server.py --config ./my-config.json
  python server.py --model-mode swap --startup-model tts --idle-timeout 60
        """,
    )

    parser.add_argument("--port", type=int, default=8200, help="Port to listen on (default: 8200)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--config", type=str, default=None, help="Path to config.json")
    parser.add_argument("--log-level", type=str, default="info", help="Logging level")

    # Model configuration — override config.json
    parser.add_argument("--tts-model", type=str, help="TTS model ID or path")
    parser.add_argument("--stt-model", type=str, help="STT model ID or path")
    parser.add_argument("--model-mode", type=str, choices=["concurrent", "swap", "tts_only", "stt_only"],
                        help="Model loading strategy")
    parser.add_argument("--dtype", type=str, help="Data type (float16, bfloat16, float32, auto)")
    parser.add_argument("--gpu-memory-utilization", type=float, help="GPU memory fraction (0.0-1.0)")
    parser.add_argument("--idle-timeout", type=int, help="Idle timeout in seconds (swap mode)")
    parser.add_argument("--max-model-len", type=int, help="Max sequence length for vLLM")
    parser.add_argument("--cuda-devices", type=str, help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--tts-vllm-port", type=int, help="Internal vLLM port for TTS")
    parser.add_argument("--stt-vllm-port", type=int, help="Internal vLLM port for STT")
    parser.add_argument("--startup-model", type=str, choices=["tts", "stt", "none"],
                        help="Which model to pre-load on startup (swap mode)")
    parser.add_argument("--vllm-extra-args", type=str, nargs="*", help="Extra args for vLLM server")

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    # Load config file, then apply CLI overrides
    global config
    config_path = args.config
    if config_path is None:
        # Try default location next to server.py
        default_config = Path(__file__).parent / "config.json"
        if default_config.exists():
            config_path = str(default_config)

    config = load_config(config_path)

    # CLI overrides
    if args.tts_model:
        config.tts_model = args.tts_model
    if args.stt_model:
        config.stt_model = args.stt_model
    if args.model_mode:
        config.model_mode = args.model_mode
    if args.dtype:
        config.dtype = args.dtype
    if args.gpu_memory_utilization is not None:
        config.gpu_memory_utilization = args.gpu_memory_utilization
    if args.idle_timeout is not None:
        config.idle_timeout_seconds = args.idle_timeout
    if args.max_model_len is not None:
        config.max_model_len = args.max_model_len
    if args.cuda_devices:
        config.cuda_visible_devices = args.cuda_devices
    if args.tts_vllm_port is not None:
        config.tts_vllm_port = args.tts_vllm_port
    if args.stt_vllm_port is not None:
        config.stt_vllm_port = args.stt_vllm_port
    if args.startup_model:
        config.startup_model = args.startup_model
    if args.vllm_extra_args:
        config.vllm_extra_args = args.vllm_extra_args

    # Re-initialize model manager with final config
    global model_manager
    model_manager = ModelManager()

    logger.info("Voxtral Bridge starting on %s:%d", args.host, args.port)
    logger.info("Config: %s", json.dumps(config.model_dump(), indent=2))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
