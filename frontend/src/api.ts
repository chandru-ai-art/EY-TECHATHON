import type {
  AdminDocument,
  AuditEvent,
  CaseFile,
  ChatApiResponse,
  ChecklistItem,
  DocumentEvidenceMatch,
  HealthInfo,
  ReadinessProgress,
  SessionDetail,
  SessionDocument,
  SessionSummary,
} from "./types";

const API_BASE = "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore parse errors
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthInfo> {
  return requestJson<HealthInfo>("/api/health");
}

export function sendChatMessage(payload: {
  session_id: string | null;
  question: string;
  language: string;
  simplify?: boolean;
  previous_answer?: string | null;
}): Promise<ChatApiResponse> {
  return requestJson<ChatApiResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function sendFeedback(messageId: number, rating: "up" | "down"): Promise<{ ok: boolean }> {
  return requestJson("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, rating }),
  });
}

export async function transcribeAudio(blob: Blob, language: string): Promise<{ text: string; language: string; provider: string }> {
  const form = new FormData();
  form.append("audio", blob, "recording.webm");
  form.append("language", language);
  return requestJson("/api/stt", { method: "POST", body: form });
}

export async function synthesizeSpeechAudio(
  text: string,
  language: string,
  slow = false
): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language, slow }),
  });
  if (!res.ok) {
    throw new Error("TTS unavailable");
  }
  return res.blob();
}

export function fetchSessions(): Promise<SessionSummary[]> {
  return requestJson<SessionSummary[]>("/api/sessions");
}

export function fetchSessionDetail(sessionId: string): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/api/sessions/${sessionId}`);
}

export function deleteSessionApi(sessionId: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/sessions/${sessionId}`, { method: "DELETE" });
}

export function fetchSessionDocuments(sessionId: string): Promise<SessionDocument[]> {
  return requestJson<SessionDocument[]>(`/api/sessions/${sessionId}/documents`);
}

export function uploadSessionDocuments(
  sessionId: string,
  files: File[],
  language: string
): Promise<{
  ok: boolean;
  session_id: string;
  uploaded: SessionDocument[];
  documents: SessionDocument[];
  total_chunks: number;
  errors: string[];
}> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  form.append("language", language);
  return requestJson(`/api/sessions/${sessionId}/documents`, {
    method: "POST",
    body: form,
  });
}

export function deleteSessionDocument(
  sessionId: string,
  docId: number
): Promise<{ ok: boolean; deleted_id: number; remaining_documents: number; total_chunks: number }> {
  return requestJson(`/api/sessions/${sessionId}/documents/${docId}`, {
    method: "DELETE",
  });
}

// --- Phase D: Checklist, Readiness, Case File, Export & Document Confirmation ---

export function fetchJourneyChecklist(sessionId: string): Promise<{
  session_id: string;
  journey_id?: string | null;
  journey_name?: string | null;
  current_stage: string;
  items: ChecklistItem[];
  evidence: DocumentEvidenceMatch[];
  readiness: ReadinessProgress;
}> {
  return requestJson(`/api/journey/${encodeURIComponent(sessionId)}/checklist`);
}

export function fetchJourneyReadiness(sessionId: string): Promise<{
  session_id: string;
  journey_id?: string | null;
  journey_name?: string | null;
  current_stage: string;
  confirmed_facts: Record<string, unknown>;
  missing_facts: string[];
  unresolved_facts: string[];
  current_question?: string | null;
  readiness: ReadinessProgress;
  evidence: DocumentEvidenceMatch[];
}> {
  return requestJson(`/api/journey/${encodeURIComponent(sessionId)}/readiness`);
}

export function generateCaseFile(sessionId: string): Promise<CaseFile> {
  return requestJson<CaseFile>(
    `/api/journey/${encodeURIComponent(sessionId)}/case-file/generate`,
    { method: "POST" }
  );
}

export function fetchJourneyAudit(sessionId: string): Promise<AuditEvent[]> {
  return requestJson<AuditEvent[]>(`/api/journey/${encodeURIComponent(sessionId)}/audit`);
}

export function confirmSessionDocument(
  sessionId: string,
  documentId: number,
  confirmed: boolean
): Promise<{ ok: boolean }> {
  return requestJson(
    `/api/journey/${encodeURIComponent(sessionId)}/documents/${documentId}/confirm`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        confirmed,
        verification_status: confirmed ? "USER_CONFIRMED" : "NEEDS_VERIFICATION",
      }),
    }
  );
}

export async function downloadCaseFileExport(
  sessionId: string,
  format: "json" | "pdf"
): Promise<Blob> {
  const res = await fetch(
    `${API_BASE}/api/journey/${encodeURIComponent(sessionId)}/case-file/export.${format}`
  );
  if (!res.ok) {
    throw new Error(`Could not export case file as ${format.toUpperCase()}`);
  }
  return res.blob();
}

export async function exportConversation(payload: {
  session_id: string | null;
  title: string;
  language: string;
  format: "pdf" | "txt";
  messages: unknown[];
}): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error("Export failed");
  }
  return res.blob();
}

// --- Admin APIs ---

function adminHeaders(token?: string): HeadersInit {
  return token ? { "X-Admin-Token": token } : {};
}

export function adminFetchDocuments(token?: string): Promise<AdminDocument[]> {
  return requestJson<AdminDocument[]>("/api/admin/documents", {
    headers: adminHeaders(token),
  });
}

export function adminUploadDocument(
  file: File,
  token?: string
): Promise<{ ok: boolean; filename: string; documents_indexed: number; chunks_indexed: number }> {
  const form = new FormData();
  form.append("file", file);
  return requestJson("/api/admin/documents/upload", {
    method: "POST",
    headers: adminHeaders(token),
    body: form,
  });
}

export function adminDeleteDocument(
  folder: string,
  filename: string,
  token?: string
): Promise<{ ok: boolean }> {
  return requestJson(`/api/admin/documents/${encodeURIComponent(folder)}/${encodeURIComponent(filename)}`, {
    method: "DELETE",
    headers: adminHeaders(token),
  });
}

export function adminReindex(token?: string): Promise<{
  ok: boolean;
  documents_indexed: number;
  chunks_indexed: number;
  vector_backend: string;
}> {
  return requestJson("/api/admin/reindex", {
    method: "POST",
    headers: adminHeaders(token),
  });
}

export function adminSearchTest(
  query: string,
  token?: string
): Promise<{
  query: string;
  expanded_query: string;
  results: Array<{
    document_name: string;
    section?: string;
    page?: number;
    text: string;
    score: number;
    vec_score: number;
    bm25_score: number;
  }>;
}> {
  return requestJson("/api/admin/search", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...adminHeaders(token) },
    body: JSON.stringify({ query, top_k: 4 }),
  });
}
