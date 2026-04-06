import { useState, useCallback, useEffect } from "react";
import TTSService from "../services/TTSService";
import { getSettings } from "../stores/settingsStore";

/**
 * React hook for Text-to-Speech playback via Voxtral TTS.
 *
 * Usage:
 *   const { isSpeaking, speak, stop } = useTTS();
 *   // After LLM response:
 *   speak("Hello world");
 *   // To cancel:
 *   stop();
 */
export function useTTS() {
  const [isSpeaking, setIsSpeaking] = useState(false);

  useEffect(() => {
    TTSService.setOnPlayStateChange(setIsSpeaking);
    return () => {
      TTSService.setOnPlayStateChange(null);
    };
  }, []);

  const speak = useCallback(async (text: string) => {
    const { ttsVoice } = getSettings();
    const voice = ttsVoice || "allison";
    try {
      await TTSService.speakStreaming(text, voice);
    } catch {
      // Fallback to non-streaming
      try {
        await TTSService.speak(text, voice);
      } catch {
        // TTS failed entirely — non-fatal, just log
      }
    }
  }, []);

  const stop = useCallback(() => {
    TTSService.stop();
  }, []);

  return { isSpeaking, speak, stop };
}
