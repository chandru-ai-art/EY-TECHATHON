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
  UnifiedAttachment,
  UserMemoryItem,
  WorkspaceChatMessage,
  WorkspaceCitation,
  WorkspaceDetail,
  WorkspaceDocument,
  WorkspaceSummary,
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
  workspace_id?: string | null;
  stt_language?: string | null;
  stt_confidence?: number | null;
}): Promise<ChatApiResponse> {
  return requestJson<ChatApiResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function streamChatMessage(
  payload: {
    session_id: string | null;
    question: string;
    language: string;
    simplify?: boolean;
    previous_answer?: string | null;
    workspace_id?: string | null;
    stt_language?: string | null;
    stt_confidence?: number | null;
  },
  handlers: {
    onMeta: (meta: Record<string, unknown>) => void;
    onToken: (text: string) => void;
    onDone: (messageId: number) => void;
    onError: (detail: string) => void;
  },
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      try {
        const evt = JSON.parse(jsonStr) as Record<string, unknown>;
        if (evt.type === "meta") handlers.onMeta(evt);
        else if (evt.type === "token") handlers.onToken(String(evt.text || ""));
        else if (evt.type === "done") handlers.onDone(Number(evt.message_id || 0));
        else if (evt.type === "error") handlers.onError(String(evt.detail || "Stream error"));
      } catch {
        // ignore malformed chunk
      }
    }
  }
}

export function fetchMemories(): Promise<UserMemoryItem[]> {
  return requestJson<UserMemoryItem[]>("/api/memory");
}

export function saveMemory(payload: {
  key: string;
  value: string;
  category?: string;
  consent: boolean;
}): Promise<UserMemoryItem> {
  return requestJson<UserMemoryItem>("/api/memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function updateMemory(
  id: number,
  payload: { value: string; category?: string }
): Promise<UserMemoryItem> {
  return requestJson<UserMemoryItem>(`/api/memory/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteMemory(id: number): Promise<{ ok: boolean }> {
  return requestJson(`/api/memory/${id}`, { method: "DELETE" });
}

export function deleteAllUserData(): Promise<{
  ok: boolean;
  sessions_deleted: number;
  memories_deleted: number;
}> {
  return requestJson("/api/privacy/data", { method: "DELETE" });
}

export function sendFeedback(messageId: number, rating: "up" | "down"): Promise<{ ok: boolean }> {
  return requestJson("/api/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message_id: messageId, rating }),
  });
}

export interface TranscribeResult {
  text: string;
  language: string;
  confidence?: number;
  provider: string;
  latency_ms?: number;
}

export async function transcribeAudio(
  blob: Blob,
  language: string,
  filename = "recording.webm"
): Promise<TranscribeResult> {
  const form = new FormData();
  form.append("audio", blob, filename);
  form.append("language", language);
  return requestJson<TranscribeResult>("/api/stt", { method: "POST", body: form });
}

export async function synthesizeSpeechAudio(
  text: string,
  language: string,
  slow = false
): Promise<{ blob: Blob; provider: string }> {
  const res = await fetch(`${API_BASE}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language, slow }),
  });
  if (!res.ok) {
    throw new Error("TTS unavailable");
  }
  const provider = res.headers.get("X-TTS-Provider") || "local-tts";
  const blob = await res.blob();
  return { blob, provider };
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

export function fetchUnifiedAttachments(
  sessionId: string
): Promise<{ session_id: string; workspace_id: string | null; attachments: UnifiedAttachment[] }> {
  return requestJson(`/api/sessions/${sessionId}/attachments`);
}

export function uploadUnifiedAttachments(
  sessionId: string,
  files: File[],
  language: string
): Promise<{
  ok: boolean;
  session_id: string;
  workspace_id: string;
  uploaded: Array<Record<string, unknown>>;
  attachments: UnifiedAttachment[];
  chunks_indexed: number;
  errors: string[];
}> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  form.append("language", language);
  return requestJson(`/api/sessions/${sessionId}/attachments`, {
    method: "POST",
    body: form,
  });
}

export function deleteUnifiedAttachment(
  sessionId: string,
  attachmentId: string
): Promise<{ ok: boolean; deleted_id: string | number; chunks_indexed?: number }> {
  return requestJson(`/api/sessions/${sessionId}/attachments/${encodeURIComponent(attachmentId)}`, {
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

// --- Mode A: Universal Document Intelligence APIs ---

export function createDocumentWorkspace(name = "My Document Workspace"): Promise<WorkspaceSummary> {
  return requestJson("/api/document-workspaces", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function listDocumentWorkspaces(): Promise<WorkspaceSummary[]> {
  return requestJson("/api/document-workspaces");
}

export function getDocumentWorkspace(workspaceId: string): Promise<WorkspaceDetail> {
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}`);
}

export function uploadWorkspaceDocuments(
  workspaceId: string,
  files: File[]
): Promise<{
  ok: boolean;
  workspace_id: string;
  uploaded: WorkspaceDocument[];
  documents: WorkspaceDocument[];
  chunks_indexed: number;
  errors: string[];
}> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}/documents`, {
    method: "POST",
    body: form,
  });
}

export function deleteWorkspaceDocument(
  workspaceId: string,
  documentId: string
): Promise<{ ok: boolean; chunks_indexed: number }> {
  return requestJson(
    `/api/document-workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" }
  );
}

export function reprocessWorkspaceDocument(
  workspaceId: string,
  documentId: string
): Promise<{ ok: boolean; document: WorkspaceDocument; chunks_indexed: number }> {
  return requestJson(
    `/api/document-workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}/reprocess`,
    { method: "POST" }
  );
}

export function askWorkspace(
  workspaceId: string,
  payload: {
    question: string;
    language: string;
    document_ids?: string[] | null;
    explain_level?: "default" | "simple" | "beginner" | "technical" | "step_by_step";
  }
): Promise<{
  workspace_id: string;
  answer: string;
  grounded: boolean;
  citations: WorkspaceCitation[];
  provider: string;
  ocr_disclosure?: string | null;
}> {
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function summarizeWorkspace(
  workspaceId: string,
  payload: {
    document_ids?: string[] | null;
    style: "short" | "detailed" | "section_wise" | "overview";
    language: string;
  }
): Promise<{ workspace_id: string; summary: string; citations: WorkspaceCitation[]; provider: string }> {
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}/summarize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function compareWorkspace(
  workspaceId: string,
  payload: { document_ids: string[]; focus?: string | null; language: string }
): Promise<{ workspace_id: string; comparison: string; citations: WorkspaceCitation[]; provider: string }> {
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function extractWorkspace(
  workspaceId: string,
  payload: {
    document_ids?: string[] | null;
    extract_kind:
      | "key_points"
      | "tables"
      | "dates"
      | "names"
      | "formulas"
      | "definitions"
      | "action_items"
      | "study_notes"
      | "mcqs";
    language: string;
  }
): Promise<{
  workspace_id: string;
  extract_kind: string;
  extracted: string;
  is_ai_study_aid?: boolean;
  citations: WorkspaceCitation[];
  provider: string;
}> {
  return requestJson(`/api/document-workspaces/${encodeURIComponent(workspaceId)}/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export type { WorkspaceChatMessage };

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
