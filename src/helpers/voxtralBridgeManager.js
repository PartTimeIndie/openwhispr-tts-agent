const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");
const http = require("http");
const debugLogger = require("./debugLogger");
const {
  findAvailablePort,
  resolveBinaryPath,
  gracefulStopProcess,
} = require("../utils/serverUtils");

const PORT_RANGE_START = 8200;
const PORT_RANGE_END = 8220;
const STARTUP_TIMEOUT_MS = 120000; // 2 min — vLLM model loading can be slow
const STARTUP_POLL_INTERVAL_MS = 500;
const HEALTH_CHECK_INTERVAL_MS = 5000;
const HEALTH_CHECK_TIMEOUT_MS = 2000;

class VoxtralBridgeManager {
  constructor() {
    this.process = null;
    this.port = null;
    this.ready = false;
    this.startupPromise = null;
    this.healthCheckInterval = null;
    this.cachedBinaryPath = null;
  }

  /**
   * Resolve the voxtral-bridge binary path.
   * Checks for a PyInstaller-packaged executable first, then falls back to
   * running the Python script directly in development mode.
   */
  getBinaryPath() {
    if (this.cachedBinaryPath) return this.cachedBinaryPath;

    const platformArch = `${process.platform}-${process.arch}`;
    const binaryName =
      process.platform === "win32"
        ? `voxtral-bridge-${platformArch}.exe`
        : `voxtral-bridge-${platformArch}`;

    const resolved = resolveBinaryPath(binaryName);
    if (resolved) {
      this.cachedBinaryPath = resolved;
      return resolved;
    }

    // Dev fallback: look for the Python script in voxtral-bridge/server.py
    const devScript = path.resolve(__dirname, "..", "..", "voxtral-bridge", "server.py");
    if (fs.existsSync(devScript)) {
      this.cachedBinaryPath = devScript;
      return devScript;
    }

    return null;
  }

  isAvailable() {
    return this.getBinaryPath() !== null;
  }

  async start(options = {}) {
    if (this.startupPromise) return this.startupPromise;
    if (this.ready) return;
    if (this.process) await this.stop();

    this.startupPromise = this._doStart(options);
    try {
      await this.startupPromise;
    } finally {
      this.startupPromise = null;
    }
  }

  async _doStart(options = {}) {
    const binaryPath = this.getBinaryPath();
    if (!binaryPath) throw new Error("voxtral-bridge binary/script not found");

    this.port = await findAvailablePort(PORT_RANGE_START, PORT_RANGE_END);

    const isPythonScript = binaryPath.endsWith(".py");
    const args = ["--port", String(this.port), "--host", "127.0.0.1"];

    // Pass configurable options as CLI args
    if (options.modelMode) args.push("--model-mode", options.modelMode);
    if (options.ttsModel) args.push("--tts-model", options.ttsModel);
    if (options.sttModel) args.push("--stt-model", options.sttModel);
    if (options.dtype) args.push("--dtype", options.dtype);
    if (options.gpuMemoryUtilization != null) args.push("--gpu-memory-utilization", String(options.gpuMemoryUtilization));
    if (options.idleTimeout != null) args.push("--idle-timeout", String(options.idleTimeout));
    if (options.maxModelLen != null) args.push("--max-model-len", String(options.maxModelLen));
    if (options.cudaDevices) args.push("--cuda-devices", options.cudaDevices);
    if (options.startupModel) args.push("--startup-model", options.startupModel);

    let command, spawnArgs;
    if (isPythonScript) {
      // Dev mode: run via python
      command = process.platform === "win32" ? "python" : "python3";
      spawnArgs = [binaryPath, ...args];
    } else {
      // Production: run compiled binary
      command = binaryPath;
      spawnArgs = args;
    }

    debugLogger.debug("Starting voxtral-bridge", {
      port: this.port,
      command,
      args: spawnArgs,
      isPythonScript,
    });

    this.process = spawn(command, spawnArgs, {
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
      env: {
        ...process.env,
        CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES || "0",
      },
    });

    let stderrBuffer = "";
    let exitCode = null;

    this.process.stdout.on("data", (data) => {
      debugLogger.debug("voxtral-bridge stdout", { data: data.toString().trim() });
    });

    this.process.stderr.on("data", (data) => {
      stderrBuffer += data.toString();
      debugLogger.debug("voxtral-bridge stderr", { data: data.toString().trim() });
    });

    this.process.on("error", (error) => {
      debugLogger.error("voxtral-bridge process error", { error: error.message });
      this.ready = false;
    });

    this.process.on("close", (code) => {
      exitCode = code;
      debugLogger.debug("voxtral-bridge process exited", { code });
      this.ready = false;
      this.process = null;
      this._stopHealthCheck();
    });

    await this._waitForReady(() => ({ stderr: stderrBuffer, exitCode }));
    this._startHealthCheck();

    debugLogger.info("voxtral-bridge started successfully", { port: this.port });
  }

  async _waitForReady(getProcessInfo) {
    const startTime = Date.now();
    let pollCount = 0;

    while (Date.now() - startTime < STARTUP_TIMEOUT_MS) {
      if (!this.process || this.process.killed) {
        const info = getProcessInfo ? getProcessInfo() : {};
        const stderr = info.stderr ? info.stderr.trim().slice(0, 300) : "";
        const details = stderr || (info.exitCode !== null ? `exit code: ${info.exitCode}` : "");
        throw new Error(
          `voxtral-bridge process died during startup${details ? `: ${details}` : ""}`
        );
      }

      pollCount++;
      if (await this._checkHealth()) {
        this.ready = true;
        debugLogger.debug("voxtral-bridge ready", {
          startupTimeMs: Date.now() - startTime,
          pollCount,
        });
        return;
      }

      await new Promise((resolve) => setTimeout(resolve, STARTUP_POLL_INTERVAL_MS));
    }

    throw new Error(`voxtral-bridge failed to start within ${STARTUP_TIMEOUT_MS}ms`);
  }

  _checkHealth() {
    return new Promise((resolve) => {
      const req = http.request(
        {
          hostname: "127.0.0.1",
          port: this.port,
          path: "/healthz",
          method: "GET",
          timeout: HEALTH_CHECK_TIMEOUT_MS,
        },
        (res) => {
          resolve(true);
          res.resume();
        }
      );

      req.on("error", () => resolve(false));
      req.on("timeout", () => {
        req.destroy();
        resolve(false);
      });
      req.end();
    });
  }

  _startHealthCheck() {
    this._stopHealthCheck();
    this.healthCheckInterval = setInterval(async () => {
      if (!this.process) {
        this._stopHealthCheck();
        return;
      }
      if (!(await this._checkHealth())) {
        debugLogger.warn("voxtral-bridge health check failed");
        this.ready = false;
      }
    }, HEALTH_CHECK_INTERVAL_MS);
  }

  _stopHealthCheck() {
    if (this.healthCheckInterval) {
      clearInterval(this.healthCheckInterval);
      this.healthCheckInterval = null;
    }
  }

  async stop() {
    this._stopHealthCheck();

    if (!this.process) {
      this.ready = false;
      return;
    }

    debugLogger.debug("Stopping voxtral-bridge");

    try {
      await gracefulStopProcess(this.process);
    } catch (error) {
      debugLogger.error("Error stopping voxtral-bridge", { error: error.message });
    }

    this.process = null;
    this.ready = false;
    this.port = null;
  }

  isReady() {
    return this.ready;
  }

  getPort() {
    return this.port;
  }

  getBaseUrl() {
    return `http://127.0.0.1:${this.port}`;
  }

  getStatus() {
    return {
      available: this.isAvailable(),
      running: this.ready && this.process !== null,
      port: this.port,
    };
  }

  /**
   * Get detailed model loading status from the bridge.
   */
  async getModelsStatus() {
    if (!this.ready) return null;

    const fetch = (await import("node-fetch")).default;
    try {
      const resp = await fetch(`${this.getBaseUrl()}/v1/models/status`);
      if (!resp.ok) return null;
      return resp.json();
    } catch {
      return null;
    }
  }

  /**
   * Update bridge configuration at runtime (hot-reload).
   * Useful for changing model_mode, models, VRAM settings without restarting.
   */
  async updateConfig(configUpdate) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;
    const resp = await fetch(`${this.getBaseUrl()}/v1/config`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(configUpdate),
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Config update failed: ${body.slice(0, 200)}`);
    }

    return resp.json();
  }

  /**
   * Get the current bridge configuration.
   */
  async getConfig() {
    if (!this.ready) return null;

    const fetch = (await import("node-fetch")).default;
    try {
      const resp = await fetch(`${this.getBaseUrl()}/v1/config`);
      if (!resp.ok) return null;
      return resp.json();
    } catch {
      return null;
    }
  }

  /**
   * Manually load a specific model (tts or stt).
   */
  async loadModel(which) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;
    const resp = await fetch(`${this.getBaseUrl()}/v1/models/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: which }),
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Model load failed: ${body.slice(0, 200)}`);
    }

    return resp.json();
  }

  /**
   * Manually unload a specific model (tts or stt).
   */
  async unloadModel(which) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;
    const resp = await fetch(`${this.getBaseUrl()}/v1/models/unload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: which }),
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Model unload failed: ${body.slice(0, 200)}`);
    }

    return resp.json();
  }

  // -----------------------------------------------------------------------
  // STT — Transcription via bridge
  // -----------------------------------------------------------------------

  async transcribe(audioBuffer, options = {}) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const FormData = (await import("form-data")).default;
    const fetch = (await import("node-fetch")).default;

    const form = new FormData();
    form.append("file", Buffer.from(audioBuffer), {
      filename: "audio.wav",
      contentType: "audio/wav",
    });
    if (options.language) form.append("language", options.language);
    form.append("model", "voxtral-transcribe");

    const startTime = Date.now();
    const resp = await fetch(`${this.getBaseUrl()}/v1/audio/transcriptions`, {
      method: "POST",
      body: form,
      headers: form.getHeaders(),
      timeout: 120000,
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Voxtral transcription failed (${resp.status}): ${body.slice(0, 200)}`);
    }

    const result = await resp.json();
    return {
      success: true,
      text: result.text || "",
      language: result.language,
      elapsed: Date.now() - startTime,
    };
  }

  // -----------------------------------------------------------------------
  // TTS — Synthesis via bridge
  // -----------------------------------------------------------------------

  async synthesize(text, voice = "allison", options = {}) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;

    const resp = await fetch(`${this.getBaseUrl()}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "voxtral-tts",
        input: text,
        voice: voice,
        response_format: options.format || "wav",
        speed: options.speed || 1.0,
        stream: false,
      }),
      timeout: 300000,
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Voxtral TTS failed (${resp.status}): ${body.slice(0, 200)}`);
    }

    return resp.buffer();
  }

  /**
   * Returns the bridge base URL so the renderer can stream TTS directly.
   */
  getSynthesizeStreamUrl() {
    if (!this.ready) return null;
    return `${this.getBaseUrl()}/v1/audio/speech`;
  }

  // -----------------------------------------------------------------------
  // Voice management
  // -----------------------------------------------------------------------

  async listVoices() {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;
    const resp = await fetch(`${this.getBaseUrl()}/v1/voices`);
    if (!resp.ok) throw new Error(`Failed to list voices: ${resp.status}`);
    const data = await resp.json();
    return data.voices || [];
  }

  async cloneVoice(name, audioBuffer) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const FormData = (await import("form-data")).default;
    const fetch = (await import("node-fetch")).default;

    const form = new FormData();
    form.append("name", name);
    form.append("file", Buffer.from(audioBuffer), {
      filename: "reference.wav",
      contentType: "audio/wav",
    });

    const resp = await fetch(`${this.getBaseUrl()}/v1/voices/clone`, {
      method: "POST",
      body: form,
      headers: form.getHeaders(),
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Voice clone failed: ${body.slice(0, 200)}`);
    }

    return resp.json();
  }

  async deleteVoice(voiceId) {
    if (!this.ready) throw new Error("voxtral-bridge is not running");

    const fetch = (await import("node-fetch")).default;
    const resp = await fetch(`${this.getBaseUrl()}/v1/voices/${voiceId}`, {
      method: "DELETE",
    });

    if (!resp.ok) {
      const body = await resp.text();
      throw new Error(`Voice delete failed: ${body.slice(0, 200)}`);
    }

    return resp.json();
  }
}

module.exports = VoxtralBridgeManager;
