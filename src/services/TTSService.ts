/**
 * TTSService — Text-to-Speech playback via Voxtral TTS.
 *
 * Supports two modes:
 * 1. Streaming: fetches audio chunks from the bridge URL and plays them
 *    progressively via Web Audio API (~90ms time-to-first-audio).
 * 2. Full buffer: fetches complete audio via IPC, then plays. Used as fallback.
 */

import logger from "../utils/logger";

class TTSService {
  private audioContext: AudioContext | null = null;
  private _isPlaying = false;
  private abortController: AbortController | null = null;
  private scheduledSources: AudioBufferSourceNode[] = [];
  private onPlayStateChange: ((playing: boolean) => void) | null = null;

  /**
   * Register a callback for play state changes.
   */
  setOnPlayStateChange(callback: ((playing: boolean) => void) | null) {
    this.onPlayStateChange = callback;
  }

  private setPlaying(value: boolean) {
    this._isPlaying = value;
    this.onPlayStateChange?.(value);
  }

  /**
   * Stream TTS audio from the Voxtral bridge.
   * Fetches audio as a streaming response and schedules chunks for
   * gapless playback using Web Audio API.
   */
  async speakStreaming(text: string, voice: string): Promise<void> {
    this.stop();
    this.setPlaying(true);
    this.abortController = new AbortController();

    try {
      // Get the bridge URL from the main process
      const { url } = await window.electronAPI.voxtralSynthesizeStreamUrl();

      // Fetch streaming audio from bridge
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "voxtral-tts",
          input: text,
          voice,
          response_format: "wav",
          stream: true,
        }),
        signal: this.abortController.signal,
      });

      if (!response.ok) {
        throw new Error(`TTS request failed: ${response.status}`);
      }

      if (!response.body) {
        throw new Error("No response body for TTS streaming");
      }

      // Initialize AudioContext on first use (must be after user gesture)
      if (!this.audioContext) {
        this.audioContext = new AudioContext({ sampleRate: 24000 });
      }

      // Resume if suspended (browser autoplay policy)
      if (this.audioContext.state === "suspended") {
        await this.audioContext.resume();
      }

      const reader = response.body.getReader();
      let nextStartTime = this.audioContext.currentTime;

      // Accumulate bytes — decodeAudioData needs complete audio chunks
      let accumulated = new Uint8Array(0);
      const MIN_CHUNK_SIZE = 8192; // Minimum bytes before attempting decode

      while (true) {
        const { done, value } = await reader.read();
        if (done || !this._isPlaying) break;

        // Append new data to accumulator
        const newAccumulated = new Uint8Array(accumulated.length + value.length);
        newAccumulated.set(accumulated);
        newAccumulated.set(value, accumulated.length);
        accumulated = newAccumulated;

        // Only attempt decode when we have enough data
        if (accumulated.length < MIN_CHUNK_SIZE) continue;

        try {
          const audioBuffer = await this.audioContext.decodeAudioData(
            accumulated.buffer.slice(0)
          );

          const source = this.audioContext.createBufferSource();
          source.buffer = audioBuffer;
          source.connect(this.audioContext.destination);
          source.start(nextStartTime);
          nextStartTime += audioBuffer.duration;
          this.scheduledSources.push(source);

          // Reset accumulator after successful decode
          accumulated = new Uint8Array(0);
        } catch {
          // Not enough data for a valid audio frame yet — keep accumulating
        }
      }

      // Decode any remaining data
      if (accumulated.length > 0 && this._isPlaying) {
        try {
          const audioBuffer = await this.audioContext.decodeAudioData(
            accumulated.buffer.slice(0)
          );
          const source = this.audioContext.createBufferSource();
          source.buffer = audioBuffer;
          source.connect(this.audioContext.destination);
          source.start(nextStartTime);
          nextStartTime += audioBuffer.duration;
          this.scheduledSources.push(source);
        } catch {
          logger.debug("Failed to decode final TTS audio chunk", {}, "tts");
        }
      }

      // Wait for all scheduled audio to finish playing
      const remainingTime = nextStartTime - (this.audioContext?.currentTime ?? 0);
      if (remainingTime > 0 && this._isPlaying) {
        await new Promise((resolve) => setTimeout(resolve, remainingTime * 1000));
      }
    } catch (error: unknown) {
      if ((error as Error).name === "AbortError") {
        // Expected when stop() is called during playback
        return;
      }
      logger.debug("TTS streaming error", { error: (error as Error).message }, "tts");
      throw error;
    } finally {
      this.setPlaying(false);
      this.scheduledSources = [];
    }
  }

  /**
   * Non-streaming fallback: fetch full audio buffer via IPC, then play.
   * Used when the bridge URL is not directly reachable from the renderer.
   */
  async speak(text: string, voice: string): Promise<void> {
    this.stop();
    this.setPlaying(true);

    try {
      const buffer = await window.electronAPI.voxtralSynthesize(text, voice);
      if (!this._isPlaying) return; // Cancelled while waiting

      if (!this.audioContext) {
        this.audioContext = new AudioContext();
      }

      if (this.audioContext.state === "suspended") {
        await this.audioContext.resume();
      }

      const audioBuffer = await this.audioContext.decodeAudioData(buffer);
      const source = this.audioContext.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(this.audioContext.destination);
      source.onended = () => {
        this.setPlaying(false);
      };
      source.start();
      this.scheduledSources.push(source);
    } catch (error: unknown) {
      this.setPlaying(false);
      logger.debug("TTS playback error", { error: (error as Error).message }, "tts");
      throw error;
    }
  }

  /**
   * Immediately stop any current TTS playback.
   */
  stop(): void {
    this.setPlaying(false);

    // Abort any in-flight fetch
    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
    }

    // Stop all scheduled audio sources
    for (const source of this.scheduledSources) {
      try {
        source.stop();
      } catch {
        // Already stopped or not yet started
      }
    }
    this.scheduledSources = [];
  }

  get playing(): boolean {
    return this._isPlaying;
  }
}

export default new TTSService();
