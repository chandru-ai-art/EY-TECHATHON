import { useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Copy,
  FileText,
  Info,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import type { ChatMessage, SourceCitation } from "../types";
import type { UIStrings } from "../i18n";

interface AnswerCardProps {
  message: ChatMessage;
  strings: UIStrings;
  onFeedback: (messageId: number, rating: "up" | "down") => void;
  onOpenReadiness?: () => void;
  isLatest?: boolean;
}

function CitationBlock({ src, idx }: { src: SourceCitation; idx: number }) {
  return (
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
              ? "Official Approved"
              : src.source_layer === "demo"
                ? "Demo"
                : "Your Document"}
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
      <p className="mt-1.5 text-sm leading-relaxed text-[#445B73]">
        {src.excerpt}…
      </p>
    </div>
  );
}

export function AnswerCard({
  message,
  strings,
  onFeedback,
  onOpenReadiness,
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

  const approvedSources =
    message.approved_sources && message.approved_sources.length > 0
      ? message.approved_sources
      : message.sources.filter((s) => s.source_layer === "approved_pack");
  const citizenSources =
    message.citizen_sources && message.citizen_sources.length > 0
      ? message.citizen_sources
      : message.sources.filter((s) => s.source_layer !== "approved_pack");

  const isGeneral = message.grounding_layer === "general_knowledge";
  const isClarification = Boolean(message.clarification_question);
  const evidenceLabel =
    message.evidence_state === "VERIFIED"
      ? "Verified"
      : message.evidence_state === "PARTIALLY_SUPPORTED"
        ? "Partially Supported"
        : message.evidence_state === "CONFLICTING_SOURCES"
          ? "Conflicting Sources"
          : message.evidence_state === "NOT_FOUND"
            ? "Not Found"
            : null;
  const answerSourceLabel =
    message.answer_source === "llm"
      ? "Local LLM"
      : message.answer_source === "extractive_fallback"
        ? "Extractive Fallback"
        : message.answer_source === "policy_guardrail"
          ? "Policy"
          : null;

  return (
    <article
      className={`nami-card-in rounded-3xl border bg-white p-5 sm:p-6 ${
        message.grounded
          ? isLatest
            ? "border-[#1E7D5A]/30 shadow-[0_8px_28px_rgba(18,38,58,0.06)]"
            : "border-[#D5E2EC]"
          : isGeneral
            ? "border-[#1B6CA8]/30 bg-[#F9FCFF]"
            : "border-[#E3C18D] bg-[#FFFBF4]"
      }`}
    >
      {/* Status row */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-sm font-semibold ${
            message.grounding_layer === "approved_pack" && message.grounded
              ? "bg-[#E6F4EE] text-[#176448]"
              : message.grounding_layer === "citizen_upload" && message.grounded
                ? "bg-[#E6F2FA] text-[#145485]"
                : message.grounding_layer === "dual_layer" && message.grounded
                  ? "bg-[#E6F4EE] text-[#176448]"
                  : isGeneral
                    ? "bg-[#E6F2FA] text-[#145485]"
                    : message.grounded
                      ? "bg-[#E6F4EE] text-[#176448]"
                      : "bg-[#FDF3E4] text-[#8A510F]"
          }`}
        >
          {message.grounded ? (
            <ShieldCheck className="h-4 w-4 shrink-0" />
          ) : isGeneral ? (
            <Sparkles className="h-4 w-4 shrink-0" />
          ) : (
            <Info className="h-4 w-4 shrink-0" />
          )}
          {message.grounding_layer === "approved_pack" && message.grounded
            ? "Official Approved Source"
            : message.grounding_layer === "citizen_upload" && message.grounded
              ? "From Your Document"
              : message.grounding_layer === "dual_layer" && message.grounded
                ? "Approved + Your Document"
                : isGeneral
                  ? "General Explanation"
                  : isClarification
                    ? "Quick Question"
                    : message.grounding_layer === "unavailable"
                      ? "Official Info Unavailable"
                      : message.grounded
                        ? strings.verifiedBadge
                        : strings.notFoundBadge}
        </span>

        <div className="flex flex-wrap items-center gap-1.5">
          {evidenceLabel && !isGeneral && (
            <span
              className={`rounded-full px-2.5 py-1 text-[11px] font-semibold tracking-wide ${
                message.evidence_state === "VERIFIED"
                  ? "bg-[#E6F4EE] text-[#176448]"
                  : message.evidence_state === "PARTIALLY_SUPPORTED"
                    ? "bg-[#E6F2FA] text-[#145485]"
                    : message.evidence_state === "CONFLICTING_SOURCES"
                      ? "bg-[#FEECEB] text-[#B42318]"
                      : "bg-[#FDF3E4] text-[#8A510F]"
              }`}
            >
              {evidenceLabel}
            </span>
          )}
          {answerSourceLabel && (
            <span className="rounded-full bg-[#F4F8FB] px-2.5 py-1 text-[11px] font-medium text-[#35516B]">
              {answerSourceLabel}
            </span>
          )}
          {message.language && (
            <span className="rounded-full bg-[#F4F8FB] px-2.5 py-1 text-[11px] font-semibold uppercase tracking-wide text-[#35516B]">
              {message.language}
              {message.code_mixed ? " · mix" : ""}
            </span>
          )}
          {message.provider && (
            <span className="hidden rounded-full bg-[#F4F8FB] px-2.5 py-1 text-[11px] font-medium text-[#5B728A] sm:inline">
              {message.provider}
            </span>
          )}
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
      </div>

      {/* Large, calm, highly legible answer text */}
      <div className="space-y-2.5 text-[1.18rem] leading-[1.7] text-[#12263A] sm:text-[1.26rem]">
        {lines.map((line, i) => (
          <p key={i} className="max-w-[65ch]">
            {line}
          </p>
        ))}
      </div>

      {/* Explicit general knowledge notice (never confuse with official government rules) */}
      {message.general_knowledge_notice && (
        <p className="mt-3 inline-flex items-center gap-1.5 rounded-xl bg-[#EDF4F9] px-3 py-1.5 text-xs font-medium text-[#35516B]">
          <Info className="h-3.5 w-3.5 shrink-0" />
          {message.general_knowledge_notice}
        </p>
      )}

      {/* Inline Checklist Card when journey returns document requirements */}
      {message.checklist_items && message.checklist_items.length > 0 && (
        <div className="mt-4 rounded-2xl border border-[#1E7D5A]/25 bg-[#F2F9F6] p-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-[#176448]">
            <ClipboardCheck className="h-4 w-4" />
            <span>Document Checklist</span>
          </div>
          <ul className="space-y-1.5 text-sm text-[#12263A]">
            {message.checklist_items.map((item) => (
              <li
                key={item.checklist_item_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-white px-3 py-2"
              >
                <span className="font-medium">{item.document_description || item.document_type}</span>
                <span className="rounded-full bg-[#EDF4F9] px-2.5 py-0.5 text-xs font-semibold text-[#145485]">
                  {item.evidence_status}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Inline Case File / Readiness Summary Card */}
      {message.case_file_summary && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#D5E2EC] bg-[#F4F8FB] p-4">
          <div className="text-sm text-[#12263A]">
            <p className="font-semibold">
              Preparation Summary ({message.case_file_summary.case_status})
            </p>
            {message.case_file_summary.authority_disclaimer && (
              <p className="mt-0.5 text-xs text-[#445B73]">
                {message.case_file_summary.authority_disclaimer}
              </p>
            )}
          </div>
          {onOpenReadiness && (
            <button
              type="button"
              onClick={onOpenReadiness}
              className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-full bg-[#1E7D5A] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#176448]"
            >
              <ClipboardCheck className="h-4 w-4" />
              View Readiness Report
            </button>
          )}
        </div>
      )}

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

      {/* Expanded separated source attribution */}
      {showSources && message.sources.length > 0 && (
        <div className="nami-card-in mt-3 space-y-3 rounded-2xl bg-[#F4F8FB] p-4">
          {approvedSources.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-[#176448]">
                Official Approved Sources
              </p>
              {approvedSources.map((src, idx) => (
                <CitationBlock key={`app-${src.document_name}-${idx}`} src={src} idx={idx} />
              ))}
            </div>
          )}
          {citizenSources.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-[#145485]">
                Your Uploaded Documents
              </p>
              {citizenSources.map((src, idx) => (
                <CitationBlock key={`cit-${src.document_name}-${idx}`} src={src} idx={idx} />
              ))}
            </div>
          )}
        </div>
      )}
    </article>
  );
}
