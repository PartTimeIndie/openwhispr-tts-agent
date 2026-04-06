import { ChatInput } from "../chat/ChatInput";
import type { AgentState } from "../chat/types";

interface AgentInputProps {
  agentState: AgentState;
  partialTranscript: string;
  onTextSubmit?: (text: string) => void;
  onCancel?: () => void;
  isSpeaking?: boolean;
  onStopSpeaking?: () => void;
}

export function AgentInput({ isSpeaking, onStopSpeaking, ...props }: AgentInputProps) {
  return (
    <div className="relative">
      {isSpeaking && (
        <div className="flex items-center justify-center gap-2 px-3 py-1.5 text-xs text-muted-foreground border-t border-border/50">
          <span className="inline-flex gap-0.5">
            <span className="w-1 h-3 bg-primary/60 rounded-full animate-pulse" />
            <span className="w-1 h-3 bg-primary/60 rounded-full animate-pulse [animation-delay:150ms]" />
            <span className="w-1 h-3 bg-primary/60 rounded-full animate-pulse [animation-delay:300ms]" />
          </span>
          <span>Speaking...</span>
          {onStopSpeaking && (
            <button
              onClick={onStopSpeaking}
              className="ml-1 text-xs text-muted-foreground hover:text-foreground underline"
            >
              Stop
            </button>
          )}
        </div>
      )}
      <ChatInput {...props} autoFocus />
    </div>
  );
}
