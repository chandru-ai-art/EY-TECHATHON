import { useCallback, useEffect, useState } from "react";
import { Cpu, Database, Mic, RefreshCw, ShieldCheck, Volume2, X } from "lucide-react";
import { fetchHealth } from "../api";
import type { HealthInfo } from "../types";

export function LocalStatusBadge() {
  const [open, setOpen] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const h = await fetchHealth();
      setHealth(h);
    } catch {
      // silent if offline
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const isLocalOnly = health?.local_only !== false;
  const mem = health?.runtime?.memory;
  const memLabel = mem && mem.total_mb > 0
    ? `${(mem.available_mb / 1024).toFixed(1)} / ${(mem.total_mb / 1024).toFixed(1)} GB free`
    : "—";

  return (
    <>
      <button
        type="button"
        onClick={() => {
          setOpen(true);
          load();
        }}
        title={isLocalOnly ? "100% Local AI Engine Status" : "Hybrid Cloud + Local AI Engine Status"}
        className="inline-flex min-h-[42px] cursor-pointer items-center gap-1.5 rounded-full border border-[#1E7D5A]/30 bg-[#E6F4EE] px-3 py-1.5 text-xs font-semibold text-[#176448] transition-colors hover:bg-[#D5ECE2]"
      >
        <ShieldCheck className="h-4 w-4 shrink-0" />
        <span className="hidden md:inline">{isLocalOnly ? "100% Local AI" : "AI Engine"}</span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="AI Engine Status"
          className="fixed inset-0 z-50 flex items-end justify-center bg-[#0F2438]/40 p-0 backdrop-blur-[2px] sm:items-center sm:p-4"
          onClick={() => setOpen(false)}
        >
          <div
            className="nami-card-in w-full max-w-md rounded-t-3xl bg-white p-6 shadow-2xl sm:rounded-3xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#E6F4EE] text-[#176448]">
                  <ShieldCheck className="h-5 w-5" />
                </span>
                <div>
                  <h2 className="text-lg font-bold text-[#12263A]">
                    {isLocalOnly ? "Local AI Status" : "AI Engine Status"}
                  </h2>
                  <p className="text-xs text-[#445B73]">
                    {isLocalOnly
                      ? "Zero cloud APIs • Runs on this device"
                      : "Cloud LLM active • Speech & retrieval run locally"}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={load}
                  aria-label="Refresh status"
                  className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
                >
                  <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
                </button>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  aria-label="Close"
                  className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {!health ? (
              <p className="py-6 text-center text-sm text-[#445B73]">Checking local services…</p>
            ) : (
              <div className="space-y-2.5 text-sm">
                <div className="flex items-start gap-3 rounded-2xl border border-[#E3ECF3] bg-[#F8FBFD] p-3">
                  <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-[#1B6CA8]" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold text-[#12263A]">LLM Generation</p>
                    <p className="truncate text-xs text-[#445B73]">{health.llm_provider}</p>
                    {(health.gemini || health.openrouter || health.groq || health.freellmapi) && (
                      <div className="mt-1 space-y-0.5 text-[11px] text-[#5B728A]">
                        <p>
                          Gemini: {health.gemini?.configured ? health.gemini.model : "not set"} • OpenRouter:{" "}
                          {health.openrouter?.configured ? health.openrouter.model : "not set"}
                        </p>
                        <p>
                          Groq: {health.groq?.configured ? health.groq.model : "not set"} • FreeLLMAPI:{" "}
                          {health.freellmapi?.configured
                            ? `${health.freellmapi.model} (${health.freellmapi.status || "configured"})`
                            : health.freellmapi?.status === "connected" || health.freellmapi?.status === "reachable_auth_required"
                              ? `gateway ${health.freellmapi.status}`
                              : health.freellmapi?.status === "disabled"
                                ? "disabled"
                                : "not set"}
                        </p>
                        {health.freellmapi?.last_routed_via && (
                          <p>Last FreeLLMAPI route: {health.freellmapi.last_routed_via}</p>
                        )}
                      </div>
                    )}
                    {health.ollama?.installed_models && health.ollama.installed_models.length > 0 && (
                      <p className="mt-0.5 text-[11px] text-[#5B728A]">
                        Ollama models: {health.ollama.installed_models.join(", ")}
                      </p>
                    )}
                  </div>
                </div>

                <div className="flex items-start gap-3 rounded-2xl border border-[#E3ECF3] bg-[#F8FBFD] p-3">
                  <Mic className="mt-0.5 h-4 w-4 shrink-0 text-[#0E7C86]" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold text-[#12263A]">Speech Recognition (STT + VAD)</p>
                    <p className="break-words text-xs text-[#445B73]">{health.stt_provider}</p>
                  </div>
                </div>

                <div className="flex items-start gap-3 rounded-2xl border border-[#E3ECF3] bg-[#F8FBFD] p-3">
                  <Volume2 className="mt-0.5 h-4 w-4 shrink-0 text-[#1E7D5A]" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold text-[#12263A]">Local Voice Output (TTS)</p>
                    <p className="break-words text-xs text-[#445B73]">{health.tts_provider}</p>
                  </div>
                </div>

                <div className="flex items-start gap-3 rounded-2xl border border-[#E3ECF3] bg-[#F8FBFD] p-3">
                  <Database className="mt-0.5 h-4 w-4 shrink-0 text-[#145485]" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold text-[#12263A]">Retrieval & OCR</p>
                    <p className="break-words text-xs text-[#445B73]">{health.vector_backend}</p>
                    <p className="mt-0.5 text-[11px] text-[#5B728A]">
                      pgvector: {health.pgvector?.available ? "active" : "fallback numpy"} • OCR:{" "}
                      {health.ocr?.available
                        ? `${health.ocr.installed_langs.length} packs`
                        : "install tesseract-ocr"}
                    </p>
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-2xl border border-[#E3ECF3] bg-white px-3.5 py-2.5 text-xs">
                  <span className="font-semibold text-[#12263A]">Host RAM headroom</span>
                  <span className={mem?.low_memory ? "font-semibold text-[#9A5B13]" : "font-semibold text-[#176448]"}>
                    {memLabel}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
