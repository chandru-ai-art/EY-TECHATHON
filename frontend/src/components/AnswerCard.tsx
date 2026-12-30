import { useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  FileText,
  Info,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import type { ChatMessage } from "../types";
import type { UIStrings } from "../i18n";

interface AnswerCardProps {
  message: ChatMessage;
  strings: UIStrings;
  onFeedback: (messageId: number, rating: "up" | "down") => void;
  isLatest?: boolean;
}

export function AnswerCard({
  message,
  strings,
  onFeedback,
  isLatest = false,
}: AnswerCardProps) {
  const [showSources, setShowSources] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const lines = message.content
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  return (
    <article
      className={`nami-card-in rounded-3xl border bg-white p-5 sm:p-6 ${
        message.grounded
          ? isLatest
            ? "border-[#1E7D5A]/30 shadow-[0_8px_28px_rgba(18,38,58,0.06)]"
            : "border-[#D5E2EC]"
          : "border-[#E3C18D] bg-[#FFFBF4]"
      }`}
    >
      {/* Status row */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-sm font-semibold ${
            message.grounding_layer === "approved_pack"
              ? "bg-[#E6F4EE] text-[#176448]"
              : message.grounding_layer === "citizen_upload" && message.grounded
                ? "bg-[#E6F2FA] text-[#145485]"
                : message.grounding_layer === "dual_layer" && message.grounded
                  ? "bg-[#E6F4EE] text-[#176448]"
                  : message.grounded
                    ? "bg-[#E6F4EE] text-[#176448]"
                    : "bg-[#FDF3E4] text-[#8A510F]"
          }`}
        >
          {message.grounded ? (
            <ShieldCheck className="h-4 w-4 shrink-0" />
          ) : (
            <Info className="h-4 w-4 shrink-0" />
          )}
          {message.grounding_layer === "approved_pack" && message.grounded
            ? "Approved Service Source"
            : message.grounding_layer === "citizen_upload" && message.grounded
              ? "Citizen Uploaded Document"
              : message.grounding_layer === "dual_layer" && message.grounded
                ? "Dual-Layer (Approved + Citizen)"
                : message.grounding_layer === "unavailable"
                  ? "Approved Info Unavailable"
                  : message.grounded
                    ? strings.verifiedBadge
                    : strings.notFoundBadge}
        </span>

        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-full border border-[#D5E2EC] bg-white px-3.5 py-1.5 text-sm font-medium text-[#12263A] hover:bg-[#F4F8FB]"
        >
          {copied ? (
            <Check className="h-4 w-4 text-[#1E7D5A]" />
          ) : (
            <Copy className="h-4 w-4 text-[#445B73]" />
          )}
          {copied ? strings.copied : strings.copyAnswer}
        </button>
      </div>

      {/* Large, calm, highly legible answer text */}
      <div className="space-y-2.5 text-[1.18rem] leading-[1.7] text-[#12263A] sm:text-[1.26rem]">
        {lines.map((line, i) => (
          <p key={i} className="max-w-[65ch]">
            {line}
          </p>
        ))}
      </div>

      {/* Official Source toggle + Feedback */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[#E6EEF5] pt-4">
        <div>
          {message.sources.length > 0 && (
            <button
              type="button"
              onClick={() => setShowSources((v) => !v)}
              aria-expanded={showSources}
              className="inline-flex min-h-[42px] cursor-pointer items-center gap-1.5 rounded-full bg-[#EDF4F9] px-4 py-2 text-sm font-semibold text-[#1B6CA8] hover:bg-[#DDEAF5]"
            >
              <FileText className="h-4 w-4" />
              {showSources ? strings.hideSource : strings.showSource}
              <span className="ml-0.5 rounded-full bg-white px-2 py-0.5 text-xs text-[#12263A]">
                {message.sources.length}
              </span>
              {showSources ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden text-sm text-[#445B73] sm:inline">
            {strings.helpfulPrompt}
          </span>
          <button
            type="button"
            onClick={() => onFeedback(message.id, "up")}
            aria-label="Helpful"
            aria-pressed={message.feedback === "up"}
            className={`flex h-11 w-11 cursor-pointer items-center justify-center rounded-full border transition-colors ${
              message.feedback === "up"
                ? "border-[#1E7D5A] bg-[#E6F4EE] text-[#176448]"
                : "border-[#D5E2EC] bg-white text-[#445B73] hover:bg-[#F4F8FB]"
            }`}
          >
            <ThumbsUp className="h-5 w-5" />
          </button>
          <button
            type="button"
            onClick={() => onFeedback(message.id, "down")}
            aria-label="Not helpful"
            aria-pressed={message.feedback === "down"}
            className={`flex h-11 w-11 cursor-pointer items-center justify-center rounded-full border transition-colors ${
              message.feedback === "down"
                ? "border-[#9A5B13] bg-[#FDF3E4] text-[#8A510F]"
                : "border-[#D5E2EC] bg-white text-[#445B73] hover:bg-[#F4F8FB]"
            }`}
          >
            <ThumbsDown className="h-5 w-5" />
          </button>
        </div>
      </div>

      {/* Expanded official source attribution */}
      {showSources && message.sources.length > 0 && (
        <div className="nami-card-in mt-3 space-y-2.5 rounded-2xl bg-[#F4F8FB] p-4">
          {message.sources.map((src, idx) => (
            <div
              key={`${src.document_name}-${idx}`}
              className="rounded-xl border border-[#D5E2EC] bg-white p-3.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm font-semibold text-[#12263A]">
                <span className="break-all">{src.document_name}</span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                      src.source_layer === "approved_pack"
                        ? "bg-[#E6F4EE] text-[#176448]"
                        : src.source_layer === "demo"
                          ? "bg-[#EDF4F9] text-[#445B73]"
                          : "bg-[#E6F2FA] text-[#145485]"
                    }`}
                  >
                    {src.source_layer === "approved_pack"
                      ? "Approved"
                      : src.source_layer === "demo"
                        ? "Demo"
                        : "Citizen Upload"}
                  </span>
                  {src.version && (
                    <span className="rounded-full bg-[#F4F8FB] px-2 py-0.5 text-xs font-medium text-[#445B73]">
                      v{src.version}
                    </span>
                  )}
                  <span className="rounded-full bg-[#E6F4EE] px-2.5 py-0.5 text-xs font-semibold text-[#176448]">
                    {src.page ? `Page ${src.page}` : src.section || "Section"}
                  </span>
                </div>
              </div>
              {src.chunk_id && (
                <p className="mt-0.5 text-[11px] text-[#61788E]">
                  ID: {src.chunk_id}
                </p>
              )}
              <p className="mt-1.5 text-sm leading-relaxed text-[#445B73]">
                {src.excerpt}…
              </p>
            </div>
          ))}
        </div>
      )}
    </article>
  );
}
