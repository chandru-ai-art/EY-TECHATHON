import { Mic, Square, Volume2 } from "lucide-react";
import type { VoiceState } from "../types";
import type { UIStrings } from "../i18n";

interface MicButtonProps {
  state: VoiceState;
  strings: UIStrings;
  onPress: () => void;
  disabled?: boolean;
  interimText?: string;
  audioLevel?: number;
}

export function MicButton({
  state,
  strings,
  onPress,
  disabled,
  interimText,
  audioLevel = 0,
}: MicButtonProps) {
  const isListening = state === "listening";
  const isThinking = state === "thinking";
  const isSpeaking = state === "speaking";

  const statusLabel = isListening
    ? strings.micListening
    : isThinking
      ? strings.micThinking
      : isSpeaking
        ? strings.micSpeaking
        : strings.micTapToSpeak;

  const hintLabel = isListening || isSpeaking ? strings.micStopHint : "";

  const buttonBg = isListening
    ? "bg-[#0E7C86] hover:bg-[#0B666F] shadow-[0_14px_34px_rgba(14,124,134,0.34)]"
    : isSpeaking
      ? "bg-[#1E7D5A] hover:bg-[#176448] shadow-[0_14px_34px_rgba(30,125,90,0.3)]"
      : isThinking
        ? "bg-[#1B6CA8]/90 shadow-[0_12px_28px_rgba(27,108,168,0.24)]"
        : "bg-[#1B6CA8] hover:bg-[#145485] shadow-[0_16px_38px_rgba(27,108,168,0.32)]";

  return (
    <div className="flex flex-col items-center justify-center">
      <div className="relative flex h-44 w-44 items-center justify-center sm:h-48 sm:w-48">
        {/* Soft concentric state rings */}
        {state === "idle" && (
          <span
            aria-hidden="true"
            className="nami-idle-ring pointer-events-none absolute inset-3 rounded-full border-2 border-[#1B6CA8]/30 bg-[#1B6CA8]/8"
          />
        )}
        {isListening && (
          <>
            <span
              aria-hidden="true"
              className="nami-listen-ring pointer-events-none absolute inset-2 rounded-full bg-[#0E7C86]/22"
            />
            <span
              aria-hidden="true"
              className="nami-listen-ring-delayed pointer-events-none absolute inset-2 rounded-full border-2 border-[#0E7C86]/45"
            />
          </>
        )}
        {isSpeaking && (
          <span
            aria-hidden="true"
            className="nami-speak-ring pointer-events-none absolute inset-2 rounded-full bg-[#1E7D5A]/20"
          />
        )}
        {isThinking && (
          <span
            aria-hidden="true"
            className="nami-think-orbit pointer-events-none absolute inset-2 rounded-full border-[3.5px] border-[#1B6CA8]/18 border-t-[#1B6CA8]"
          />
        )}

        <button
          type="button"
          onClick={onPress}
          disabled={disabled || isThinking}
          aria-label={statusLabel}
          className={`relative z-10 flex h-32 w-32 cursor-pointer flex-col items-center justify-center rounded-full text-white transition-transform duration-150 active:scale-95 disabled:cursor-wait sm:h-36 sm:w-36 ${buttonBg}`}
        >
          {isListening ? (
            <div className="flex flex-col items-center gap-2">
              <div className="flex h-9 items-end gap-1.5" aria-hidden="true">
                {[0.45, 0.85, 1.0, 0.8, 0.5].map((weight, i) => {
                  const pct = Math.max(24, Math.min(100, Math.round((0.25 + audioLevel * weight * 1.15) * 100)));
                  return (
                    <span
                      key={i}
                      style={{ height: `${pct}%`, transition: "height 90ms linear" }}
                      className="w-1.5 rounded-full bg-white"
                    />
                  );
                })}
              </div>
              <Square className="h-4 w-4 fill-white/90 text-white/90" />
            </div>
          ) : isSpeaking ? (
            <Volume2 className="h-12 w-12" strokeWidth={2.1} />
          ) : isThinking ? (
            <div className="flex items-center gap-2" aria-hidden="true">
              <span className="h-3 w-3 animate-bounce rounded-full bg-white [animation-delay:-0.25s]" />
              <span className="h-3 w-3 animate-bounce rounded-full bg-white [animation-delay:-0.1s]" />
              <span className="h-3 w-3 animate-bounce rounded-full bg-white" />
            </div>
          ) : (
            <Mic className="h-13 w-13 sm:h-14 sm:w-14" strokeWidth={2.1} />
          )}
        </button>
      </div>

      <p
        aria-live="polite"
        className={`mt-2 text-center text-lg font-semibold sm:text-xl ${
          isListening
            ? "text-[#0B666F]"
            : isSpeaking
              ? "text-[#176448]"
              : "text-[#12263A]"
        }`}
      >
        {statusLabel}
      </p>

      {hintLabel && (
        <p className="mt-0.5 text-center text-sm text-[#445B73]">{hintLabel}</p>
      )}

      {isListening && interimText && (
        <div className="nami-card-in mt-3 max-w-lg rounded-2xl border border-[#0E7C86]/25 bg-white px-5 py-3 text-center text-lg font-medium text-[#12263A] shadow-sm">
          “{interimText}”
        </div>
      )}
    </div>
  );
}
