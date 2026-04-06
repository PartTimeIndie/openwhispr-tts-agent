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

  // Bridge config state
  const [bridgeConfig, setBridgeConfig] = useState<Record<string, unknown> | null>(null);
  const [modelsStatus, setModelsStatus] = useState<{
    model_mode: string;
    tts: { ready: boolean; loading: boolean; model_id: string };
    stt: { ready: boolean; loading: boolean; model_id: string };
  } | null>(null);
  const [configSaving, setConfigSaving] = useState(false);

  // Local editable copies of bridge config fields
  const [editModelMode, setEditModelMode] = useState("swap");
  const [editTtsModel, setEditTtsModel] = useState("mistralai/Voxtral-4B-TTS-2603");
  const [editSttModel, setEditSttModel] = useState("mistralai/Voxtral-Transcribe-0825");
  const [editDtype, setEditDtype] = useState("float16");
  const [editGpuMem, setEditGpuMem] = useState("0.90");
  const [editIdleTimeout, setEditIdleTimeout] = useState("30");

  // Fetch bridge config when TTS is enabled
  useEffect(() => {
    if (!ttsEnabled) return;
    const fetchConfig = async () => {
      const cfg = await window.electronAPI?.voxtralGetConfig?.();
      if (cfg) {
        setBridgeConfig(cfg);
        setEditModelMode((cfg.model_mode as string) || "swap");
        setEditTtsModel((cfg.tts_model as string) || "mistralai/Voxtral-4B-TTS-2603");
        setEditSttModel((cfg.stt_model as string) || "mistralai/Voxtral-Transcribe-0825");
        setEditDtype((cfg.dtype as string) || "float16");
        setEditGpuMem(String(cfg.gpu_memory_utilization ?? 0.9));
        setEditIdleTimeout(String(cfg.idle_timeout_seconds ?? 30));
      }
      const status = await window.electronAPI?.voxtralModelsStatus?.();
      if (status) setModelsStatus(status as typeof modelsStatus);
    };
    fetchConfig();
    // Refresh models status every 5s
    const interval = setInterval(async () => {
      const status = await window.electronAPI?.voxtralModelsStatus?.();
      if (status) setModelsStatus(status as typeof modelsStatus);
    }, 5000);
    return () => clearInterval(interval);
  }, [ttsEnabled]);

  const handleSaveBridgeConfig = useCallback(async () => {
    setConfigSaving(true);
    try {
      await window.electronAPI?.voxtralUpdateConfig?.({
        model_mode: editModelMode,
        tts_model: editTtsModel,
        stt_model: editSttModel,
        dtype: editDtype,
        gpu_memory_utilization: parseFloat(editGpuMem),
        idle_timeout_seconds: parseInt(editIdleTimeout, 10),
      });
      const cfg = await window.electronAPI?.voxtralGetConfig?.();
      if (cfg) setBridgeConfig(cfg);
    } catch {
      // Config update failed — non-fatal
    } finally {
      setConfigSaving(false);
    }
  }, [editModelMode, editTtsModel, editSttModel, editDtype, editGpuMem, editIdleTimeout]);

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

          {/* Advanced Bridge Configuration */}
          {ttsEnabled && (
            <div>
              <SectionHeader
                title={t("tts.bridgeConfig", "Bridge Configuration")}
                description={t("tts.bridgeConfigDescription", "Advanced settings for the Voxtral Bridge server. Changes are applied at runtime.")}
              />
              <SettingsPanel>
                {/* Model Status Indicator */}
                {modelsStatus && (
                  <SettingsPanelRow>
                    <div className="w-full space-y-1.5">
                      <div className="text-xs font-medium text-foreground mb-1">{t("tts.modelStatus", "Model Status")}</div>
                      <div className="flex items-center gap-2 text-xs">
                        <span className={`w-2 h-2 rounded-full ${modelsStatus.tts.ready ? "bg-green-500" : modelsStatus.tts.loading ? "bg-yellow-500 animate-pulse" : "bg-muted-foreground/30"}`} />
                        <span className="text-muted-foreground">TTS:</span>
                        <span>{modelsStatus.tts.ready ? "Loaded" : modelsStatus.tts.loading ? "Loading..." : "Not loaded"}</span>
                        <span className="text-muted-foreground/50 ml-1 truncate max-w-[200px]">{modelsStatus.tts.model_id}</span>
                      </div>
                      <div className="flex items-center gap-2 text-xs">
                        <span className={`w-2 h-2 rounded-full ${modelsStatus.stt.ready ? "bg-green-500" : modelsStatus.stt.loading ? "bg-yellow-500 animate-pulse" : "bg-muted-foreground/30"}`} />
                        <span className="text-muted-foreground">STT:</span>
                        <span>{modelsStatus.stt.ready ? "Loaded" : modelsStatus.stt.loading ? "Loading..." : "Not loaded"}</span>
                        <span className="text-muted-foreground/50 ml-1 truncate max-w-[200px]">{modelsStatus.stt.model_id}</span>
                      </div>
                      <div className="flex gap-2 mt-2">
                        <button
                          onClick={() => window.electronAPI?.voxtralLoadModel?.("tts")}
                          className="text-xs px-2 py-1 rounded bg-surface-1 dark:bg-surface-raised border border-border/50 hover:bg-muted transition-colors"
                        >
                          Load TTS
                        </button>
                        <button
                          onClick={() => window.electronAPI?.voxtralLoadModel?.("stt")}
                          className="text-xs px-2 py-1 rounded bg-surface-1 dark:bg-surface-raised border border-border/50 hover:bg-muted transition-colors"
                        >
                          Load STT
                        </button>
                        <button
                          onClick={() => window.electronAPI?.voxtralUnloadModel?.("tts")}
                          className="text-xs px-2 py-1 rounded bg-surface-1 dark:bg-surface-raised border border-border/50 hover:bg-muted transition-colors"
                        >
                          Unload TTS
                        </button>
                        <button
                          onClick={() => window.electronAPI?.voxtralUnloadModel?.("stt")}
                          className="text-xs px-2 py-1 rounded bg-surface-1 dark:bg-surface-raised border border-border/50 hover:bg-muted transition-colors"
                        >
                          Unload STT
                        </button>
                      </div>
                    </div>
                  </SettingsPanelRow>
                )}

                {/* Model Mode */}
                <SettingsPanelRow>
                  <SettingsRow
                    label={t("tts.modelMode", "Model Mode")}
                    description={t("tts.modelModeDescription", "How to manage GPU VRAM between TTS and STT models")}
                  >
                    <select
                      value={editModelMode}
                      onChange={(e) => setEditModelMode(e.target.value)}
                      className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-ring/40"
                    >
                      <option value="swap">Swap (16GB VRAM)</option>
                      <option value="concurrent">Concurrent (&gt;24GB VRAM)</option>
                      <option value="tts_only">TTS Only</option>
                      <option value="stt_only">STT Only</option>
                    </select>
                  </SettingsRow>
                </SettingsPanelRow>

                {/* TTS Model */}
                <SettingsPanelRow>
                  <SettingsRow
                    label={t("tts.ttsModelId", "TTS Model")}
                    description={t("tts.ttsModelIdDescription", "HuggingFace model ID or local path for TTS")}
                  >
                    <input
                      type="text"
                      value={editTtsModel}
                      onChange={(e) => setEditTtsModel(e.target.value)}
                      className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 w-[260px] focus:outline-none focus:ring-2 focus:ring-ring/40"
                    />
                  </SettingsRow>
                </SettingsPanelRow>

                {/* STT Model */}
                <SettingsPanelRow>
                  <SettingsRow
                    label={t("tts.sttModelId", "STT Model")}
                    description={t("tts.sttModelIdDescription", "HuggingFace model ID or local path for STT")}
                  >
                    <input
                      type="text"
                      value={editSttModel}
                      onChange={(e) => setEditSttModel(e.target.value)}
                      className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 w-[260px] focus:outline-none focus:ring-2 focus:ring-ring/40"
                    />
                  </SettingsRow>
                </SettingsPanelRow>

                {/* Dtype */}
                <SettingsPanelRow>
                  <SettingsRow
                    label={t("tts.dtype", "Data Type")}
                    description={t("tts.dtypeDescription", "Precision for model inference. float16 is recommended for most GPUs.")}
                  >
                    <select
                      value={editDtype}
                      onChange={(e) => setEditDtype(e.target.value)}
                      className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 focus:outline-none focus:ring-2 focus:ring-ring/40"
                    >
                      <option value="float16">float16</option>
                      <option value="bfloat16">bfloat16</option>
                      <option value="float32">float32</option>
                      <option value="auto">auto</option>
                    </select>
                  </SettingsRow>
                </SettingsPanelRow>

                {/* GPU Memory Utilization */}
                <SettingsPanelRow>
                  <SettingsRow
                    label={t("tts.gpuMemory", "GPU Memory")}
                    description={t("tts.gpuMemoryDescription", "Fraction of GPU VRAM for vLLM (0.5-1.0). Lower = safer, higher = more capacity.")}
                  >
                    <input
                      type="number"
                      min="0.1"
                      max="1.0"
                      step="0.05"
                      value={editGpuMem}
                      onChange={(e) => setEditGpuMem(e.target.value)}
                      className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 w-[80px] focus:outline-none focus:ring-2 focus:ring-ring/40"
                    />
                  </SettingsRow>
                </SettingsPanelRow>

                {/* Idle Timeout (swap mode) */}
                {editModelMode === "swap" && (
                  <SettingsPanelRow>
                    <SettingsRow
                      label={t("tts.idleTimeout", "Idle Timeout")}
                      description={t("tts.idleTimeoutDescription", "Seconds to keep idle model loaded before unloading (swap mode). 0 = unload immediately.")}
                    >
                      <div className="flex items-center gap-1">
                        <input
                          type="number"
                          min="0"
                          max="600"
                          step="5"
                          value={editIdleTimeout}
                          onChange={(e) => setEditIdleTimeout(e.target.value)}
                          className="text-xs bg-surface-1 dark:bg-surface-raised border border-border/50 rounded-md px-2 py-1.5 w-[70px] focus:outline-none focus:ring-2 focus:ring-ring/40"
                        />
                        <span className="text-xs text-muted-foreground">sec</span>
                      </div>
                    </SettingsRow>
                  </SettingsPanelRow>
                )}

                {/* Save Button */}
                <SettingsPanelRow>
                  <div className="w-full flex justify-end">
                    <button
                      onClick={handleSaveBridgeConfig}
                      disabled={configSaving}
                      className="text-xs px-4 py-1.5 rounded-md bg-primary text-primary-foreground hover:bg-primary/90 transition-colors disabled:opacity-50"
                    >
                      {configSaving ? t("common.saving", "Saving...") : t("tts.applyConfig", "Apply Configuration")}
                    </button>
                  </div>
                </SettingsPanelRow>
              </SettingsPanel>
            </div>
          )}
        </>
      )}
    </div>
  );
}
