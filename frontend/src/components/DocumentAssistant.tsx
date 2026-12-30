import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckSquare,
  FileCode2,
  FileSpreadsheet,
  FileText,
  GitCompare,
  Mic,
  RefreshCw,
  SendHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
} from "lucide-react";
import {
  askWorkspace,
  compareWorkspace,
  createDocumentWorkspace,
  deleteWorkspaceDocument,
  extractWorkspace,
  getDocumentWorkspace,
  listDocumentWorkspaces,
  reprocessWorkspaceDocument,
  summarizeWorkspace,
  uploadWorkspaceDocuments,
} from "../api";
import { useAudioPlayer } from "../hooks/useAudioPlayer";
import { useVoiceRecorder } from "../hooks/useVoiceRecorder";
import { getLangOption } from "../i18n";
import type { LanguageCode, WorkspaceChatMessage, WorkspaceDocument } from "../types";

interface DocumentAssistantProps {
  language: LanguageCode;
}

const ACCEPTED_EXTENSIONS =
  ".pdf,.docx,.doc,.txt,.rtf,.odt,.md,.html,.xml,.pptx,.ppt,.xlsx,.xls,.csv,.ods,.png,.jpg,.jpeg,.webp,.tiff,.bmp,.json,.jsonl,.yaml,.yml,.py,.js,.ts,.jsx,.tsx,.java,.c,.cpp,.h,.sql,.sh,.css,.scss,.zip";

export function DocumentAssistant({ language }: DocumentAssistantProps) {
  const [workspaceId, setWorkspaceId] = useState<string | null>(null);
  const [docs, setDocs] = useState<WorkspaceDocument[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [messages, setMessages] = useState<WorkspaceChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [explainLevel, setExplainLevel] = useState<"default" | "simple" | "technical" | "step_by_step">("default");
  const [uploading, setUploading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileRef = useRef<HTMLInputElement | null>(null);
  const langOption = getLangOption(language);
  const player = useAudioPlayer();

  const ensureWorkspace = useCallback(async () => {
    try {
      const existing = await listDocumentWorkspaces();
      if (existing.length > 0) {
        const wid = existing[0].workspace_id;
        setWorkspaceId(wid);
        const detail = await getDocumentWorkspace(wid);
        setDocs(detail.documents || []);
        setMessages(detail.history || []);
        return wid;
      }
      const created = await createDocumentWorkspace("My Document Workspace");
      setWorkspaceId(created.workspace_id);
      return created.workspace_id;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not initialize document workspace.");
      return null;
    }
  }, []);

  useEffect(() => {
    ensureWorkspace();
  }, [ensureWorkspace]);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const wid = workspaceId || (await ensureWorkspace());
    if (!wid) return;

    setUploading(true);
    setError(null);
    try {
      const res = await uploadWorkspaceDocuments(wid, files);
      setDocs(res.documents || []);
      if (res.errors?.length) {
        setError(res.errors.join(" | "));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleFiles(e.target.files);
    e.target.value = "";
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    handleFiles(e.dataTransfer.files);
  };

  const toggleSelect = (docId: string) => {
    setSelectedIds((prev) =>
      prev.includes(docId) ? prev.filter((x) => x !== docId) : [...prev, docId]
    );
  };

  const handleDeleteDoc = async (docId: string) => {
    if (!workspaceId) return;
    setError(null);
    try {
      await deleteWorkspaceDocument(workspaceId, docId);
      setDocs((prev) => prev.filter((d) => d.document_id !== docId));
      setSelectedIds((prev) => prev.filter((x) => x !== docId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
    }
  };

  const handleReprocessDoc = async (docId: string) => {
    if (!workspaceId) return;
    setBusy(true);
    setError(null);
    try {
      await reprocessWorkspaceDocument(workspaceId, docId);
      const detail = await getDocumentWorkspace(workspaceId);
      setDocs(detail.documents || []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reprocess failed.");
    } finally {
      setBusy(false);
    }
  };

  const activeFilterIds = selectedIds.length > 0 ? selectedIds : null;

  const handleAsk = async (rawQ: string) => {
    const q = rawQ.trim();
    if (!q || !workspaceId || busy) return;
    setBusy(true);
    setError(null);
    player.stop();
    setMessages((prev) => [
      ...prev,
      { id: Date.now(), role: "user", mode: "ask", content: q, citations: [] },
    ]);
    try {
      const res = await askWorkspace(workspaceId, {
        question: q,
        language,
        document_ids: activeFilterIds,
        explain_level: explainLevel,
      });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          mode: "ask",
          content: res.answer,
          citations: res.citations || [],
          ocr_disclosure: res.ocr_disclosure,
        },
      ]);
      player.speak(res.answer, language, langOption.speechLocale);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to answer.");
    } finally {
      setBusy(false);
    }
  };

  const recorder = useVoiceRecorder({
    locale: langOption.speechLocale,
    languageCode: language,
    onFinalTranscript: (txt) => handleAsk(txt),
    onError: () => setError("Microphone unavailable; please type your question below."),
  });

  const handleSummarize = async (style: "short" | "detailed") => {
    if (!workspaceId || busy || docs.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await summarizeWorkspace(workspaceId, {
        document_ids: activeFilterIds,
        style,
        language,
      });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now(),
          role: "assistant",
          mode: "summarize",
          content: res.summary,
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Summary failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleCompare = async () => {
    if (!workspaceId || busy) return;
    const ids = selectedIds.length >= 2 ? selectedIds : docs.slice(0, 2).map((d) => d.document_id);
    if (ids.length < 2) {
      setError("Select or upload at least 2 documents to compare.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await compareWorkspace(workspaceId, { document_ids: ids, language });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now(),
          role: "assistant",
          mode: "compare",
          content: res.comparison,
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Comparison failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleExtract = async (kind: "key_points" | "formulas" | "mcqs") => {
    if (!workspaceId || busy || docs.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await extractWorkspace(workspaceId, {
        document_ids: activeFilterIds,
        extract_kind: kind,
        language,
      });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now(),
          role: "assistant",
          mode: "extract",
          content: res.extracted,
          citations: res.citations || [],
          is_ai_study_aid: res.is_ai_study_aid,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Extraction failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleFormSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    const q = question;
    setQuestion("");
    handleAsk(q);
  };

  return (
    <div className="mx-auto w-full max-w-4xl space-y-6 px-4 pt-6 pb-12 sm:px-6">
      <div className="text-center">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E6F2FA] px-3 py-1 text-xs font-semibold text-[#145485]">
          Mode A — Universal Document Assistant (Separate from Official Citizen Services)
        </span>
        <h1 className="mt-2 text-2xl font-bold text-[#12263A] sm:text-3xl">
          Understand, Summarize &amp; Compare Any Document
        </h1>
        <p className="mt-1.5 text-base text-[#445B73]">
          Upload PDFs (including scanned/math syllabi), Word docs, PowerPoints, Excel sheets, images, JSON, or code.
        </p>
      </div>

      {/* Drag-and-drop Upload Zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        className={`rounded-3xl border-2 border-dashed p-6 text-center transition-colors ${
          dragActive
            ? "border-[#1B6CA8] bg-[#E6F2FA]"
            : "border-[#1B6CA8]/35 bg-white"
        }`}
      >
        <input
          ref={fileRef}
          type="file"
          multiple
          accept={ACCEPTED_EXTENSIONS}
          onChange={handleInputChange}
          className="hidden"
        />
        <Upload className="mx-auto h-9 w-9 text-[#1B6CA8]" />
        <p className="mt-2 text-base font-semibold text-[#12263A]">
          Drag &amp; drop files here, or tap to choose
        </p>
        <p className="mt-1 text-xs text-[#445B73]">
          PDF (native + OCR fallback), DOCX, PPTX, XLSX, CSV, PNG/JPG/WEBP, JSON, YAML, HTML, MD, Code, ZIP
        </p>
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={uploading}
          className="mt-4 inline-flex min-h-[48px] cursor-pointer items-center gap-2 rounded-full bg-[#1B6CA8] px-6 text-base font-semibold text-white hover:bg-[#145485] disabled:opacity-50"
        >
          {uploading ? "Processing & extracting…" : "Upload files"}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-2xl border border-[#E3C18D] bg-[#FDF3E4] px-4 py-3 text-sm font-medium text-[#8A510F]"
        >
          {error}
        </div>
      )}

      {/* Workspace Documents List */}
      {docs.length > 0 && (
        <section className="rounded-3xl border border-[#D5E2EC] bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-bold text-[#12263A]">
              Workspace Documents ({docs.length})
            </h2>
            <span className="text-xs text-[#445B73]">
              {selectedIds.length > 0
                ? `${selectedIds.length} selected for focused Q&A / comparison`
                : "Tap checkboxes to filter or compare specific files"}
            </span>
          </div>

          <div className="space-y-2.5">
            {docs.map((d) => {
              const checked = selectedIds.includes(d.document_id);
              const Icon =
                d.detected_format === "xlsx" || d.detected_format === "csv"
                  ? FileSpreadsheet
                  : d.detected_format === "py" || d.detected_format === "ts"
                    ? FileCode2
                    : FileText;
              return (
                <div
                  key={d.document_id}
                  className="flex flex-col gap-2 rounded-2xl border border-[#D5E2EC] bg-[#F4F8FB] p-3.5 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="flex min-w-0 items-start gap-3">
                    <button
                      type="button"
                      onClick={() => toggleSelect(d.document_id)}
                      aria-label={`Select ${d.filename}`}
                      aria-pressed={checked}
                      className={`mt-0.5 flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded-md border ${
                        checked
                          ? "border-[#1B6CA8] bg-[#1B6CA8] text-white"
                          : "border-[#94A9BD] bg-white text-transparent"
                      }`}
                    >
                      <CheckSquare className="h-4 w-4" />
                    </button>
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <Icon className="h-4 w-4 shrink-0 text-[#1B6CA8]" />
                        <span className="break-all text-sm font-bold text-[#12263A]">
                          {d.filename}
                        </span>
                        <span className="rounded-full bg-white px-2 py-0.5 text-xs font-semibold text-[#1B6CA8]">
                          {d.detected_format.toUpperCase()}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                            d.processing_status === "EXTRACTION_FAILED" || d.processing_status === "ENCRYPTED_PDF"
                              ? "bg-red-50 text-red-700"
                              : d.processing_status === "OCR_TEXT_EXTRACTED" || d.processing_status === "PARTIALLY_EXTRACTED"
                                ? "bg-[#FDF3E4] text-[#8A510F]"
                                : "bg-[#E6F4EE] text-[#176448]"
                          }`}
                        >
                          {d.processing_status}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[#445B73]">
                        Method: {d.extraction_method}
                        {d.page_count ? ` • ${d.page_count} page(s)` : ""}
                        {d.slide_count ? ` • ${d.slide_count} slide(s)` : ""}
                        {d.sheet_names?.length ? ` • Sheets: ${d.sheet_names.join(", ")}` : ""}
                        {typeof d.element_count === "number" ? ` • ${d.element_count} blocks` : ""}
                      </p>
                      {d.warnings?.length > 0 && (
                        <p className="mt-1 flex items-center gap-1 text-xs text-[#8A510F]">
                          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                          {d.warnings[0]}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5 self-end sm:self-center">
                    <button
                      type="button"
                      onClick={() => handleReprocessDoc(d.document_id)}
                      aria-label={`Reprocess ${d.filename}`}
                      className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border border-[#D5E2EC] bg-white text-[#12263A] hover:bg-[#EDF4F9]"
                    >
                      <RefreshCw className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteDoc(d.document_id)}
                      aria-label={`Delete ${d.filename}`}
                      className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-full border border-[#D5E2EC] bg-white text-[#445B73] hover:bg-red-50 hover:text-red-700"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Quick Intelligence Actions */}
          <div className="mt-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => handleSummarize("short")}
              disabled={busy}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#EDF4F9] px-4 text-sm font-semibold text-[#1B6CA8] hover:bg-[#DCE9F3] disabled:opacity-50"
            >
              <BookOpen className="h-4 w-4" />
              Short summary
            </button>
            <button
              type="button"
              onClick={() => handleSummarize("detailed")}
              disabled={busy}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#EDF4F9] px-4 text-sm font-semibold text-[#1B6CA8] hover:bg-[#DCE9F3] disabled:opacity-50"
            >
              Detailed summary
            </button>
            <button
              type="button"
              onClick={handleCompare}
              disabled={busy || docs.length < 2}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#EDF4F9] px-4 text-sm font-semibold text-[#1B6CA8] hover:bg-[#DCE9F3] disabled:opacity-45"
            >
              <GitCompare className="h-4 w-4" />
              Compare docs
            </button>
            <button
              type="button"
              onClick={() => handleExtract("key_points")}
              disabled={busy}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#E6F4EE] px-4 text-sm font-semibold text-[#176448] hover:bg-[#D5ECDF] disabled:opacity-50"
            >
              <Sparkles className="h-4 w-4" />
              Key points
            </button>
            <button
              type="button"
              onClick={() => handleExtract("formulas")}
              disabled={busy}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#E6F4EE] px-4 text-sm font-semibold text-[#176448] hover:bg-[#D5ECDF] disabled:opacity-50"
            >
              Formulas / Big-O
            </button>
            <button
              type="button"
              onClick={() => handleExtract("mcqs")}
              disabled={busy}
              className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#E6F4EE] px-4 text-sm font-semibold text-[#176448] hover:bg-[#D5ECDF] disabled:opacity-50"
            >
              Study MCQs (AI)
            </button>
          </div>
        </section>
      )}

      {/* Ask Question Bar (Voice + Text + Explanation Level) */}
      <form
        onSubmit={handleFormSubmit}
        className="rounded-3xl border border-[#D5E2EC] bg-white p-4 shadow-sm"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-[#445B73]">Explanation style:</span>
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["default", "Standard"],
                ["simple", "Simple"],
                ["step_by_step", "Step-by-step"],
                ["technical", "Technical"],
              ] as const
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                onClick={() => setExplainLevel(val)}
                className={`cursor-pointer rounded-full px-3 py-1 text-xs font-semibold ${
                  explainLevel === val
                    ? "bg-[#1B6CA8] text-white"
                    : "bg-[#EDF4F9] text-[#12263A]"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
          <button
            type="button"
            onClick={() => (recorder.isListening ? recorder.stop() : recorder.start())}
            aria-label={recorder.isListening ? "Stop voice input" : "Speak your document question"}
            className={`flex h-12 w-12 shrink-0 cursor-pointer items-center justify-center rounded-full text-white ${
              recorder.isListening ? "bg-[#0E7C86]" : "bg-[#1B6CA8] hover:bg-[#145485]"
            }`}
          >
            {recorder.isListening ? <Square className="h-4 w-4 fill-white" /> : <Mic className="h-5 w-5" />}
          </button>

          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={busy || docs.length === 0}
            placeholder={
              docs.length === 0
                ? "Upload a document above first…"
                : "Ask anything about your uploaded documents…"
            }
            className="min-h-[48px] flex-1 rounded-2xl bg-[#F4F8FB] px-4 text-base text-[#12263A] focus:bg-white focus:outline-2 focus:outline-[#1B6CA8]"
          />

          <button
            type="submit"
            disabled={busy || !question.trim() || docs.length === 0}
            className="inline-flex min-h-[48px] cursor-pointer items-center justify-center gap-2 rounded-2xl bg-[#1E7D5A] px-5 text-base font-semibold text-white hover:bg-[#176448] disabled:opacity-45"
          >
            <span>{busy ? "Working…" : "Ask"}</span>
            <SendHorizontal className="h-4 w-4" />
          </button>
        </div>
      </form>

      {/* Conversation & Grounded Citations */}
      {messages.length > 0 && (
        <section className="space-y-4">
          {messages.map((m, idx) => (
            <div
              key={`${m.id}-${idx}`}
              className={`rounded-3xl p-5 ${
                m.role === "user"
                  ? "ml-auto max-w-[88%] bg-[#1B6CA8] text-white"
                  : "border border-[#D5E2EC] bg-white text-[#12263A]"
              }`}
            >
              {m.role === "assistant" && (
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded-full bg-[#E6F2FA] px-3 py-0.5 text-xs font-semibold text-[#145485]">
                    {m.is_ai_study_aid ? "AI-Generated Study Aid (from your doc)" : `Uploaded Document Evidence (${m.mode})`}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      player.isSpeaking
                        ? player.stop()
                        : player.speak(m.content, language, langOption.speechLocale)
                    }
                    className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#EDF4F9] px-3 py-1 text-xs font-semibold text-[#1B6CA8]"
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                    {player.isSpeaking ? "Stop" : "Listen"}
                  </button>
                </div>
              )}

              <div className="whitespace-pre-wrap text-base leading-relaxed">{m.content}</div>

              {m.ocr_disclosure && (
                <p className="mt-2 text-xs font-medium text-[#8A510F]">{m.ocr_disclosure}</p>
              )}

              {m.citations?.length > 0 && (
                <div className="mt-3 space-y-1.5 border-t border-[#E6EEF5] pt-3">
                  {m.citations.map((c, ci) => (
                    <div key={ci} className="rounded-xl bg-[#F4F8FB] px-3 py-2 text-xs text-[#445B73]">
                      <strong className="text-[#12263A]">{c.document_name}</strong>
                      {c.location ? ` — ${c.location}` : ""}
                      <p className="mt-0.5 line-clamp-2">{c.excerpt}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
