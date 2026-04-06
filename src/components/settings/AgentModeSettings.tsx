import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Cloud, Key, Volume2, Upload, Trash2 } from "lucide-react";
import { useSettingsStore } from "../../stores/settingsStore";
import { HotkeyInput } from "../ui/HotkeyInput";
import { Toggle } from "../ui/toggle";
import { SettingsRow, SettingsPanel, SettingsPanelRow, SectionHeader } from "../ui/SettingsSection";
import ReasoningModelSelector from "../ReasoningModelSelector";
import { validateHotkeyForSlot } from "../../utils/hotkeyValidation";

export default function AgentModeSettings() {
  const { t } = useTranslation();
  const {
    agentEnabled,
    setAgentEnabled,
    agentKey,
    setAgentKey,
    dictationKey,
    meetingKey,
    agentModel,
    setAgentModel,
    agentProvider,
    setAgentProvider,
    agentSystemPrompt,
    setAgentSystemPrompt,
    cloudAgentMode,
    setCloudAgentMode,
    isSignedIn,
    openaiApiKey,
    setOpenaiApiKey,
    anthropicApiKey,
    setAnthropicApiKey,
    geminiApiKey,
    setGeminiApiKey,
    groqApiKey,
    setGroqApiKey,
    customReasoningApiKey,
    setCustomReasoningApiKey,
    cloudReasoningBaseUrl,
    setCloudReasoningBaseUrl,
    ttsEnabled,
    setTtsEnabled,
    ttsVoice,
    setTtsVoice,
    ttsMode,
    setTtsMode,
  } = useSettingsStore();

  const [voices, setVoices] = useState<Array<{ id: string; name: string; isCustom: boolean }>>([]);
  const [voicesLoading, setVoicesLoading] = useState(false);

  // Fetch available voices when TTS is enabled
  useEffect(() => {
    if (!ttsEnabled) return;
    setVoicesLoading(true);
    window.electronAPI?.voxtralListVoices?.()
      .then((v) => setVoices(v || []))
      .catch(() => {
        // Bridge not running — use defaults
        setVoices([
          { id: "allison", name: "Allison", isCustom: false },
          { id: "jessica", name: "Jessica", isCustom: false },
          { id: "emma", name: "Emma", isCustom: false },
          { id: "michael", name: "Michael", isCustom: false },
          { id: "james", name: "James", isCustom: false },
        ]);
      })
      .finally(() => setVoicesLoading(false));
  }, [ttsEnabled]);

  const handleCloneVoice = useCallback(async () => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "audio/*";
    input.onchange = async () => {
      const file = input.files?.[0];
      if (!file) return;
      const name = file.name.replace(/\.[^/.]+$/, "");
      const buffer = await file.arrayBuffer();
      try {
        await window.electronAPI?.voxtralCloneVoice?.(name, buffer);
        // Refresh voice list
        const v = await window.electronAPI?.voxtralListVoices?.();
        if (v) setVoices(v);
      } catch {
        // Voice cloning failed — non-fatal
      }
    };
    input.click();
  }, []);

  const handleDeleteVoice = useCallback(async (voiceId: string) => {
    try {
      await window.electronAPI?.voxtralDeleteVoice?.(voiceId);
      setVoices((prev) => prev.filter((v) => v.id !== voiceId));
    } catch {
      // Delete failed — non-fatal
    }
  }, []);

  const isCloudMode = isSignedIn && cloudAgentMode === "openwhispr";
  const isCustomMode = cloudAgentMode === "byok";

  const validateAgentHotkey = useCallback(
    (hotkey: string) =>
      validateHotkeyForSlot(
        hotkey,
        {
          "settingsPage.general.hotkey.title": dictationKey,
          "settingsPage.general.meetingHotkey.title": meetingKey,
        },
        t
      ),
    [dictationKey, meetingKey, t]
  );

  return (
    <div className="space-y-6">
      <SectionHeader
        title={t("agentMode.settings.title")}
        description={t("agentMode.settings.description")}
      />

      {/* Enable/Disable */}
      <SettingsPanel>
        <SettingsPanelRow>
          <SettingsRow
            label={t("agentMode.settings.enabled")}
            description={t("agentMode.settings.enabledDescription")}
          >
            <Toggle checked={agentEnabled} onChange={setAgentEnabled} />
          </SettingsRow>
        </SettingsPanelRow>
      </SettingsPanel>

      {agentEnabled && (
        <>
          {/* Agent Hotkey */}
          <div>
            <SectionHeader
              title={t("agentMode.settings.hotkey")}
              description={t("agentMode.settings.hotkeyDescription")}
            />
            <HotkeyInput value={agentKey} onChange={setAgentKey} validate={validateAgentHotkey} />
          </div>

          {/* Cloud / BYOK toggle */}
          {isSignedIn && (
            <SettingsPanel>
              <SettingsPanelRow>
                <button
                  onClick={() => {
                    if (!isCloudMode) setCloudAgentMode("openwhispr");
                  }}
                  className="w-full flex items-center gap-3 text-left cursor-pointer group"
                >
                  <div
                    className={`w-8 h-8 rounded-md flex items-center justify-center shrink-0 transition-colors ${
                      isCloudMode
                        ? "bg-primary/10 dark:bg-primary/15"
                        : "bg-muted/60 dark:bg-surface-raised group-hover:bg-muted dark:group-hover:bg-surface-3"
                    }`}
                  >
                    <Cloud
                      className={`w-4 h-4 transition-colors ${
                        isCloudMode ? "text-primary" : "text-muted-foreground"
                      }`}
                    />
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-foreground">
                        {t("agentMode.settings.openwhisprCloud")}
                      </span>
                      {isCloudMode && (
                        <span className="text-xs font-medium text-primary bg-primary/10 dark:bg-primary/15 px-1.5 py-px rounded-sm">
                          {t("common.active")}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-muted-foreground/80 mt-0.5">
                      {t("agentMode.settings.openwhisprCloudDescription")}
                    </p>
                  </div>
                  <div
                    className={`w-4 h-4 rounded-full border-2 shrink-0 transition-colors ${
                      isCloudMode
                        ? "border-primary bg-primary"
                        : "border-border-hover dark:border-border-subtle"
                    }`}
                  >
                    {isCloudMode && (
                      <div className="w-full h-full flex items-center justify-center">
                        <div className="w-1.5 h-1.5 rounded-full bg-primary-foreground" />
                      </div>
                    )}
                  </div>
                </button>
              </SettingsPanelRow>
              <SettingsPanelRow>
                <button
                  onClick={() => {
                    if (!isCustomMode) setCloudAgentMode("byok");
                  }}
                  className="w-full flex items-center gap-3 text-left cursor-pointer group"
                >
                  <div
                    className={`w-8 h-8 rounded-md flex items-center justify-center shrink-0 transition-colors ${
                      isCustomMode
                        ? "bg-accent/10 dark:bg-accent/15"
                        : "bg-muted/60 dark:bg-surface-raised group-hover:bg-muted dark:group-hover:bg-surface-3"
                    }`}
                  >
                    <Key
                      className={`w-4 h-4 transition-colors ${
                        isCustomMode ? "text-accent" : "text-muted-foreground"
                      }`}
                    />
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-foreground">
                        {t("agentMode.settings.customSetup")}
                      </span>
                      {isCustomMode && (
                        <span className="text-xs font-medium text-accent bg-accent/10 dark:bg-accent/15 px-1.5 py-px rounded-sm">
                          {t("common.active")}
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-muted-foreground/80 mt-0.5">
                      {t("agentMode.settings.customSetupDescription")}
                    </p>
                  </div>
                  <div
                    className={`w-4 h-4 rounded-full border-2 shrink-0 transition-colors ${
                      isCustomMode
                        ? "border-accent bg-accent"
                        : "border-border-hover dark:border-border-subtle"
                    }`}
                  >
                    {isCustomMode && (
                      <div className="w-full h-full flex items-center justify-center">
                        <div className="w-1.5 h-1.5 rounded-full bg-accent-foreground" />
                      </div>
                    )}
                  </div>
                </button>
              </SettingsPanelRow>
            </SettingsPanel>
          )}

          {/* Model selector — shown when Custom Setup is active or not signed in */}
          {(isCustomMode || !isSignedIn) && (
            <div>
              <SectionHeader
                title={t("agentMode.settings.model")}
                description={t("agentMode.settings.modelDescription")}
              />
              <ReasoningModelSelector
                reasoningModel={agentModel}
                setReasoningModel={setAgentModel}
                localReasoningProvider={agentProvider}
                setLocalReasoningProvider={setAgentProvider}
                cloudReasoningBaseUrl={cloudReasoningBaseUrl}
                setCloudReasoningBaseUrl={setCloudReasoningBaseUrl}
                openaiApiKey={openaiApiKey}
                setOpenaiApiKey={setOpenaiApiKey}
                anthropicApiKey={anthropicApiKey}
                setAnthropicApiKey={setAnthropicApiKey}
                geminiApiKey={geminiApiKey}
                setGeminiApiKey={setGeminiApiKey}
                groqApiKey={groqApiKey}
                setGroqApiKey={setGroqApiKey}
                customReasoningApiKey={customReasoningApiKey}
                setCustomReasoningApiKey={setCustomReasoningApiKey}
              />
            </div>
          )}

          {/* Custom System Prompt */}
          <div>
            <SectionHeader
              title={t("agentMode.settings.systemPrompt")}
              description={t("agentMode.settings.systemPromptDescription")}
            />
            <SettingsPanel>
              <SettingsPanelRow>
                <textarea
                  value={agentSystemPrompt}
                  onChange={(e) => setAgentSystemPrompt(e.target.value)}
                  placeholder={t("agentMode.settings.systemPromptPlaceholder")}
                  rows={4}
                  className="w-full text-xs bg-transparent border border-border/50 rounded-md px-3 py-2 resize-y focus:outline-none focus:ring-2 focus:ring-ring/40 focus:border-primary/30 placeholder:text-muted-foreground/50"
                />
              </SettingsPanelRow>
            </SettingsPanel>
          </div>

          {/* Text-to-Speech */}
          <div>
            <SectionHeader
              title={t("tts.title")}
              description={t("tts.description")}
            />

            {/* TTS Enable Toggle */}
            <SettingsPanel>
              <SettingsPanelRow>
                <SettingsRow
                  label={t("tts.enabled")}
                  description={t("tts.enabledDescription")}
                >
                  <Toggle checked={ttsEnabled} onChange={setTtsEnabled} />
                </SettingsRow>
              </SettingsPanelRow>

              {ttsEnabled && (
                <>
                  {/* TTS Mode: Local vs Cloud */}
                  <SettingsPanelRow>
                    <SettingsRow
                      label={t("tts.mode")}
                      description={
                        ttsMode === "local"
                          ? t("tts.modeLocalDescription")
                          : t("tts.modeCloudDescription")
                      }
                    >
                      <select
                        value={ttsMode}
                        onChange={(e) => setTtsMode(e.target.value)}
                        className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-ring/40"
                      >
                        <option value="local">{t("tts.modeLocal")}</option>
                        <option value="cloud">{t("tts.modeCloud")}</option>
                      </select>
                    </SettingsRow>
                  </SettingsPanelRow>

                  {/* Voice Selection */}
                  <SettingsPanelRow>
                    <SettingsRow
                      label={t("tts.voice")}
                      description={t("tts.voiceDescription")}
                    >
                      <select
                        value={ttsVoice}
                        onChange={(e) => setTtsVoice(e.target.value)}
                        disabled={voicesLoading}
                        className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-ring/40 min-w-[120px]"
                      >
                        {voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name}{v.isCustom ? " *" : ""}
                          </option>
                        ))}
                      </select>
                    </SettingsRow>
                  </SettingsPanelRow>

                  {/* Voice Cloning */}
                  <SettingsPanelRow>
                    <div className="flex items-center justify-between w-full">
                      <div>
                        <div className="text-xs font-medium text-foreground">
                          {t("tts.cloneVoice")}
                        </div>
                        <div className="text-xs text-muted-foreground/80 mt-0.5">
                          {t("tts.cloneVoiceDescription")}
                        </div>
                      </div>
                      <button
                        onClick={handleCloneVoice}
                        className="flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-md bg-surface-1 dark:bg-surface-raised border border-border/50 hover:bg-muted transition-colors"
                      >
                        <Upload className="w-3 h-3" />
                        {t("tts.cloneVoiceButton")}
                      </button>
                    </div>
                  </SettingsPanelRow>

                  {/* Custom Voices List */}
                  {voices.filter((v) => v.isCustom).length > 0 && (
                    <SettingsPanelRow>
                      <div className="w-full">
                        <div className="text-xs font-medium text-foreground mb-2">
                          {t("tts.customVoices")}
                        </div>
                        <div className="space-y-1">
                          {voices
                            .filter((v) => v.isCustom)
                            .map((v) => (
                              <div
                                key={v.id}
                                className="flex items-center justify-between text-xs py-1 px-2 rounded bg-surface-1/50 dark:bg-surface-raised/50"
                              >
                                <div className="flex items-center gap-2">
                                  <Volume2 className="w-3 h-3 text-muted-foreground" />
                                  <span>{v.name}</span>
                                </div>
                                <button
                                  onClick={() => handleDeleteVoice(v.id)}
                                  className="text-muted-foreground hover:text-destructive transition-colors p-1"
                                  title={t("tts.deleteVoice")}
                                >
                                  <Trash2 className="w-3 h-3" />
                                </button>
                              </div>
                            ))}
                        </div>
                      </div>
                    </SettingsPanelRow>
                  )}
                </>
              )}
            </SettingsPanel>
          </div>
        </>
      )}
    </div>
  );
}
