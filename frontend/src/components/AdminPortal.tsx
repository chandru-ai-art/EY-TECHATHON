import { useCallback, useEffect, useRef, useState, type ChangeEvent, type FormEvent } from "react";
import {
  ArrowLeft,
  CheckCircle2,
  Database,
  FileText,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import {
  adminDeleteDocument,
  adminFetchDocuments,
  adminReindex,
  adminSearchTest,
  adminUploadDocument,
  fetchHealth,
} from "../api";
import type { AdminDocument, HealthInfo } from "../types";
import { LocalStatusBadge } from "./LocalStatusBadge";

interface AdminPortalProps {
  onBack: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function AdminPortal({ onBack }: AdminPortalProps) {
  const [docs, setDocs] = useState<AdminDocument[]>([]);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [token, setToken] = useState("");
  const tokenRef = useRef("");
  tokenRef.current = token;
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const [testQuery, setTestQuery] = useState("");
  const [testing, setTesting] = useState(false);
  const [testHits, setTestHits] = useState<
    Array<{
      document_name: string;
      section?: string;
      page?: number;
      text: string;
      score: number;
      vec_score: number;
      bm25_score: number;
    }>
  >([]);

  const loadAll = useCallback(async (explicitToken?: string) => {
    setLoading(true);
    const activeToken = explicitToken !== undefined ? explicitToken : tokenRef.current;
    try {
      const [h, d] = await Promise.all([fetchHealth(), adminFetchDocuments(activeToken || undefined)]);
      setHealth(h);
      setDocs(d);
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Could not load knowledge base.",
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setUploading(true);
    setNotice(null);
    try {
      const res = await adminUploadDocument(file, token || undefined);
      setNotice({
        kind: "ok",
        text: `Uploaded ${res.filename} and indexed ${res.chunks_indexed} chunks across ${res.documents_indexed} documents.`,
      });
      await loadAll();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Upload failed.",
      });
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (doc: AdminDocument) => {
    if (!window.confirm(`Delete "${doc.filename}" from the official knowledge base?`)) return;
    setNotice(null);
    try {
      await adminDeleteDocument(doc.source_folder, doc.filename, token || undefined);
      setNotice({ kind: "ok", text: `Removed ${doc.filename} and updated index.` });
      await loadAll();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Delete failed.",
      });
    }
  };

  const handleReindex = async () => {
    setReindexing(true);
    setNotice(null);
    try {
      const res = await adminReindex(token || undefined);
      setNotice({
        kind: "ok",
        text: `Re-indexed ${res.documents_indexed} documents (${res.chunks_indexed} chunks).`,
      });
      await loadAll();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Re-index failed.",
      });
    } finally {
      setReindexing(false);
    }
  };

  const handleSearchTest = async (e: FormEvent) => {
    e.preventDefault();
    if (!testQuery.trim()) return;
    setTesting(true);
    try {
      const res = await adminSearchTest(testQuery.trim(), token || undefined);
      setTestHits(res.results);
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Search test failed.",
      });
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#F4F8FB] px-4 py-6 sm:px-6">
      <div className="mx-auto max-w-5xl space-y-6">
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={onBack}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-full border border-[#D5E2EC] bg-white px-4 text-base font-semibold text-[#12263A] hover:bg-[#EDF4F9]"
            >
              <ArrowLeft className="h-4 w-4" />
              Back to NAMI
            </button>
            <div>
              <h1 className="text-2xl font-bold text-[#12263A]">
                Knowledge Base Admin
              </h1>
              <p className="text-sm text-[#445B73]">
                Upload official documents (PDF, DOCX, TXT, MD) and inspect retrieval grounding
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <LocalStatusBadge />
            <button
              type="button"
              onClick={handleReindex}
              disabled={reindexing}
              className="inline-flex min-h-[46px] cursor-pointer items-center gap-2 rounded-full bg-[#1B6CA8] px-5 text-base font-semibold text-white hover:bg-[#145485] disabled:opacity-50"
            >
              <RefreshCw className={`h-4 w-4 ${reindexing ? "animate-spin" : ""}`} />
              {reindexing ? "Re-indexing…" : "Re-index all"}
            </button>
          </div>
        </header>

        {health?.admin_auth_required && (
          <div className="rounded-2xl border border-[#D5E2EC] bg-white p-4">
            <label className="block text-sm font-semibold text-[#12263A]">
              Admin token required
            </label>
            <div className="mt-2 flex gap-2">
              <input
                type="password"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="Enter ADMIN_TOKEN"
                className="flex-1 rounded-xl border border-[#D5E2EC] px-3 py-2 text-base"
              />
              <button
                type="button"
                onClick={() => loadAll(token)}
                className="cursor-pointer rounded-xl bg-[#1B6CA8] px-4 py-2 text-sm font-semibold text-white"
              >
                Unlock
              </button>
            </div>
          </div>
        )}

        {notice && (
          <div
            className={`flex items-center gap-2 rounded-2xl border px-4 py-3 text-sm font-medium ${
              notice.kind === "ok"
                ? "border-[#1E7D5A]/30 bg-[#E6F4EE] text-[#176448]"
                : "border-red-200 bg-red-50 text-red-800"
            }`}
          >
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {notice.text}
          </div>
        )}

        {/* Active Local System Status */}
        {health && (
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[
              { label: "Official documents", value: String(health.documents) },
              { label: "Indexed chunks", value: String(health.chunks) },
              { label: health.local_only === false ? "Active LLM (Cloud-enabled)" : "Local LLM", value: health.llm_provider },
              ...(health.groq || health.freellmapi
                ? [
                    {
                      label: "Groq / FreeLLMAPI",
                      value: `Groq: ${health.groq?.configured ? health.groq.model : "off"} • FreeLLMAPI: ${
                        health.freellmapi?.configured
                          ? `${health.freellmapi.model} (${health.freellmapi.status || "configured"})`
                          : health.freellmapi?.status || "off"
                      }`,
                    },
                  ]
                : []),
              { label: "Vector index", value: health.vector_backend },
              { label: "Speech-to-Text (STT)", value: health.stt_provider },
              { label: "Local Voice (TTS)", value: health.tts_provider },
              {
                label: "OCR / pgvector",
                value: `${health.ocr?.available ? `${health.ocr.installed_langs.length} Tesseract packs` : "OCR missing"} • ${health.pgvector?.available ? "pgvector ON" : "NumPy fallback"}`,
              },
              {
                label: "Host RAM free",
                value: health.runtime?.memory?.total_mb
                  ? `${(health.runtime.memory.available_mb / 1024).toFixed(1)} / ${(health.runtime.memory.total_mb / 1024).toFixed(1)} GB`
                  : "—",
              },
            ].map((item) => (
              <div
                key={item.label}
                className="rounded-2xl border border-[#D5E2EC] bg-white p-4"
              >
                <p className="text-xs font-medium text-[#445B73]">{item.label}</p>
                <p className="mt-1 break-words text-sm font-bold text-[#12263A]">
                  {item.value}
                </p>
              </div>
            ))}
          </section>
        )}

        {/* Upload Zone */}
        <section className="rounded-3xl border-2 border-dashed border-[#1B6CA8]/40 bg-white p-6 text-center">
          <Upload className="mx-auto h-10 w-10 text-[#1B6CA8]" />
          <h2 className="mt-2 text-lg font-bold text-[#12263A]">
            Upload official government document
          </h2>
          <p className="mt-1 text-sm text-[#445B73]">
            Supports PDF, DOCX, TXT, and Markdown (up to 25 MB). Automatically chunked and indexed.
          </p>
          <label className="mt-4 inline-flex min-h-[48px] cursor-pointer items-center gap-2 rounded-full bg-[#1E7D5A] px-6 text-base font-semibold text-white hover:bg-[#176448]">
            <input
              type="file"
              accept=".pdf,.docx,.txt,.md"
              onChange={handleUpload}
              disabled={uploading}
              className="hidden"
            />
            {uploading ? "Processing & indexing…" : "Choose file to upload"}
          </label>
        </section>

        {/* Document List */}
        <section className="rounded-3xl border border-[#D5E2EC] bg-white p-5">
          <div className="mb-4 flex items-center gap-2">
            <Database className="h-5 w-5 text-[#1B6CA8]" />
            <h2 className="text-lg font-bold text-[#12263A]">
              Indexed knowledge base ({docs.length})
            </h2>
          </div>

          {loading ? (
            <p className="py-8 text-center text-[#445B73]">Loading documents…</p>
          ) : docs.length === 0 ? (
            <p className="py-8 text-center text-[#445B73]">
              No documents found yet. Upload a PDF, DOCX, TXT, or MD file above.
            </p>
          ) : (
            <div className="divide-y divide-[#E6EEF5]">
              {docs.map((doc) => (
                <div
                  key={`${doc.source_folder}/${doc.filename}`}
                  className="flex flex-col gap-3 py-4 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <FileText className="h-4 w-4 shrink-0 text-[#1B6CA8]" />
                      <span className="break-all text-base font-semibold text-[#12263A]">
                        {doc.filename}
                      </span>
                      <span className="rounded-full bg-[#EDF4F9] px-2.5 py-0.5 text-xs font-semibold text-[#1B6CA8]">
                        {doc.file_type.toUpperCase()}
                      </span>
                      <span className="rounded-full bg-[#E6F4EE] px-2.5 py-0.5 text-xs font-semibold text-[#176448]">
                        {doc.chunks} chunks
                      </span>
                      <span className="text-xs text-[#61788E]">
                        {formatBytes(doc.size_bytes)}
                      </span>
                    </div>
                    {doc.preview && (
                      <p className="mt-1 line-clamp-2 text-sm text-[#445B73]">
                        {doc.preview}
                      </p>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => handleDelete(doc)}
                    className="inline-flex min-h-[40px] shrink-0 cursor-pointer items-center gap-1.5 self-start rounded-full border border-[#D5E2EC] px-3.5 text-sm font-medium text-[#445B73] hover:border-red-200 hover:bg-red-50 hover:text-red-700 sm:self-center"
                  >
                    <Trash2 className="h-4 w-4" />
                    Delete
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Grounding Retrieval Tester */}
        <section className="rounded-3xl border border-[#D5E2EC] bg-white p-5">
          <div className="mb-3 flex items-center gap-2">
            <Search className="h-5 w-5 text-[#1B6CA8]" />
            <h2 className="text-lg font-bold text-[#12263A]">
              Test grounding retrieval
            </h2>
          </div>
          <form onSubmit={handleSearchTest} className="flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              value={testQuery}
              onChange={(e) => setTestQuery(e.target.value)}
              placeholder="e.g. Mujhe ration card kaise banwana hai?"
              className="min-h-[48px] flex-1 rounded-2xl bg-[#F4F8FB] px-4 text-base text-[#12263A] focus:bg-white focus:outline-2 focus:outline-[#1B6CA8]"
            />
            <button
              type="submit"
              disabled={testing}
              className="min-h-[48px] cursor-pointer rounded-2xl bg-[#1B6CA8] px-6 text-base font-semibold text-white hover:bg-[#145485] disabled:opacity-50"
            >
              {testing ? "Searching…" : "Check matches"}
            </button>
          </form>

          {testHits.length > 0 && (
            <div className="mt-4 space-y-3">
              {testHits.map((hit, idx) => (
                <div
                  key={idx}
                  className="rounded-2xl border border-[#D5E2EC] bg-[#F4F8FB] p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-sm font-semibold text-[#12263A]">
                    <span>
                      {hit.document_name} {hit.section ? `— ${hit.section}` : ""}
                    </span>
                    <span className="rounded-full bg-white px-2.5 py-0.5 text-xs text-[#176448]">
                      score {hit.score.toFixed(3)} (vec {hit.vec_score.toFixed(2)} / bm25 {hit.bm25_score.toFixed(2)})
                    </span>
                  </div>
                  <p className="mt-1.5 text-sm leading-relaxed text-[#445B73]">
                    {hit.text}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
