export type LanguageCode =
  | "hi"
  | "en"
  | "ta"
  | "te"
  | "kn"
  | "ml"
  | "bn"
  | "mr"
  | "gu"
  | "pa";

export type VoiceState = "idle" | "listening" | "thinking" | "speaking";

export type EvidenceState =
  | "VERIFIED"
  | "PARTIALLY_SUPPORTED"
  | "NOT_FOUND"
  | "CONFLICTING_SOURCES";

export type AnswerSource =
  | "llm"
  | "extractive_fallback"
  | "policy_guardrail"
  | "unavailable";

export interface UserMemoryItem {
  id: number;
  key: string;
  value: string;
  category: string;
  created_at: string;
  updated_at: string;
}

export interface LanguageOption {
  code: LanguageCode;
  nameEn: string;
  nameNative: string;
  flag: string;
  speechLocale: string;
}

export type ApprovalStatus = "PENDING" | "APPROVED" | "REJECTED" | "EXPIRED" | "SUPERSEDED";
export type SourceLayer = "approved_pack" | "citizen_upload" | "demo";
export type GroundingLayer =
  | "approved_pack"
  | "citizen_upload"
  | "dual_layer"
  | "general_knowledge"
  | "unavailable"
  | "none";

export interface UnifiedAttachment {
  id: string;
  filename: string;
  format?: string | null;
  file_size?: number;
  status?: string;
  extraction_method?: string;
  page_count?: number | null;
  slide_count?: number | null;
  sheet_names?: string[];
  warnings?: string[];
  source: "workspace" | "session";
}

export interface SourceCitation {
  document_name: string;
  page?: number | null;
  section?: string | null;
  excerpt: string;
  score: number;
  source_layer?: SourceLayer;
  document_id?: string | null;
  version?: string | null;
  chunk_id?: string | null;
}

export interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  language: string;
  detected_language?: string | null;
  code_mixed?: boolean;
  language_source?: string;
  grounded: boolean;
  evidence_state?: EvidenceState;
  answer_source?: AnswerSource;
  sources: SourceCitation[];
  provider?: string;
  feedback?: "up" | "down" | null;
  created_at?: string;
  grounding_layer?: GroundingLayer;
  approved_sources?: SourceCitation[];
  citizen_sources?: SourceCitation[];
  request_category?: string;
  general_knowledge_notice?: string | null;
  clarification_question?: string | null;
  next_action?: { action_type?: string; message?: string } | null;
  checklist_items?: ChecklistItem[];
  readiness_summary?: ReadinessProgress | null;
  case_file_summary?: {
    case_file_id?: string;
    case_status?: string;
    journey_id?: string | null;
    journey_version?: string | null;
    authority_disclaimer?: string;
    recommended_next_action?: string | null;
    escalation_required?: boolean;
    mock_banner?: string;
  } | null;
}

export interface ChatApiResponse {
  session_id: string;
  message_id: number;
  question: string;
  answer: string;
  language: string;
  reply_language: string;
  detected_language?: string | null;
  code_mixed?: boolean;
  language_source?: string;
  is_hinglish: boolean;
  grounded: boolean;
  evidence_state?: EvidenceState;
  answer_source?: AnswerSource;
  sources: SourceCitation[];
  provider: string;
  suggested_questions: string[];
  grounding_layer?: GroundingLayer;
  approved_sources?: SourceCitation[];
  citizen_sources?: SourceCitation[];
  request_category?: string;
  general_knowledge_notice?: string | null;
  clarification_question?: string | null;
  next_action?: { action_type?: string; message?: string } | null;
  checklist_items?: ChecklistItem[];
  readiness_summary?: ReadinessProgress | null;
  case_file_summary?: ChatMessage["case_file_summary"];
  workspace_id?: string | null;
  journey_id?: string | null;
  journey_stage?: string | null;
  active_documents?: Array<{ id?: string | number; filename: string; format?: string; status?: string; source?: string }>;
}

export interface SessionSummary {
  id: string;
  title: string;
  language: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface SessionDetail {
  id: string;
  title: string;
  language: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessage[];
}

export interface AdminDocument {
  filename: string;
  source_folder: "knowledge_base" | "uploads";
  file_type: string;
  size_bytes: number;
  chunks: number;
  updated_at: string;
  preview: string;
  document_id?: string | null;
  approval_status?: ApprovalStatus;
  is_demo?: boolean;
  approval_authority?: string | null;
  version?: string;
  effective_date?: string | null;
  expiry_date?: string | null;
  upload_timestamp?: string | null;
  document_hash?: string | null;
  page_count?: number | null;
  indexing_status?: string;
}

export interface SessionDocument {
  id: number;
  filename: string;
  file_type: string;
  size_bytes: number;
  chunks_count: number;
  created_at: string;
  user_confirmed?: boolean;
  verification_status?: string;
}

export interface DocumentEvidenceMatch {
  doc_id: number;
  filename: string;
  file_type: string;
  matched_requirement_id?: string | null;
  extracted_doc_type?: string | null;
  ocr_status: "COMPLETED" | "NOT_APPLICABLE" | "UNREADABLE";
  evidence_status:
    | "NOT_PROVIDED"
    | "UPLOADED"
    | "OCR_EXTRACTED"
    | "USER_CONFIRMED"
    | "NEEDS_VERIFICATION"
    | "MISMATCH"
    | "UNREADABLE";
  user_confirmed: boolean;
  mismatch_reason?: string | null;
  confidence: number;
  provenance_note: string;
}

export interface ChecklistItem {
  checklist_item_id: string;
  requirement_id: string;
  document_type: string;
  document_description: string;
  requirement_status: "REQUIRED" | "OPTIONAL" | "CONDITIONAL" | "NOT_APPLICABLE" | "UNKNOWN";
  evidence_status: DocumentEvidenceMatch["evidence_status"];
  user_confirmation_status: "CONFIRMED" | "UNCONFIRMED" | "NOT_APPLICABLE";
  source_document_id: string;
  source_version: string;
  source_page?: number | null;
  explanation: string;
  next_action: string;
  matched_filenames: string[];
}

export interface ReadinessProgress {
  journey_available: boolean;
  requirements_known: number;
  requirements_satisfied: number;
  requirements_not_satisfied: number;
  requirements_unknown: number;
  requirements_ambiguous: number;
  documents_required: number;
  documents_provided: number;
  documents_missing: number;
  documents_needing_verification: number;
  facts_awaiting_confirmation: number;
  preparation_note: string;
}

export interface MockApplicationSummary {
  mock_banner: string;
  authority_disclaimer: string;
  stated_service_need: string;
  identified_service_pathway: string;
  confirmed_information: Record<string, unknown>;
  awaiting_confirmation: Record<string, unknown>;
  approved_requirements: Array<Record<string, unknown>>;
  supporting_documents: string[];
  missing_documents: string[];
  unresolved_conditions: string[];
  recommended_next_step: string;
  approved_referral_details: Array<{
    condition_id: string;
    description: string;
    approved_channel: string;
    source_document_id: string;
    source_version: string;
    source_page?: number | null;
  }>;
  referral_disclosure: string;
}

export interface CaseFile {
  case_file_id: string;
  session_id: string;
  journey_id?: string | null;
  journey_version?: string | null;
  generated_at: string;
  report_language: string;
  case_status: string;
  citizen_request: {
    original_request?: string;
    summarized_request?: string;
    selected_service_pathway?: string;
  };
  collected_information: {
    confirmed_facts: Record<string, unknown>;
    unconfirmed_facts: Record<string, unknown>;
    missing_facts: string[];
    unresolved_facts: string[];
  };
  requirements: Array<{
    requirement_id: string;
    requirement_status: string;
    supporting_fact_ids: string[];
    source_references: string[];
    explanation: string;
  }>;
  document_checklist: {
    required_documents: ChecklistItem[];
    provided_documents: ChecklistItem[];
    missing_documents: ChecklistItem[];
    documents_needing_verification: ChecklistItem[];
    optional_documents: ChecklistItem[];
    all_items: ChecklistItem[];
  };
  document_evidence: DocumentEvidenceMatch[];
  readiness: ReadinessProgress;
  recommendations: {
    recommended_next_action: string;
    escalation_required: boolean;
    approved_referral_information: MockApplicationSummary["approved_referral_details"];
  };
  mock_application: MockApplicationSummary;
  authority_disclaimer: string;
}

export interface AuditEvent {
  event_id: string;
  session_id: string;
  journey_id?: string | null;
  event_type: string;
  event_timestamp: string;
  source_layer: string;
  source_ids: string[];
  new_status?: string | null;
}

// --- Mode A: Universal Document Intelligence ---

export interface WorkspaceSummary {
  workspace_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  document_count: number;
}

export interface WorkspaceDocument {
  document_id: string;
  workspace_id?: string;
  filename: string;
  detected_format: string;
  mime_type?: string;
  file_size?: number;
  parser_name?: string;
  extraction_method: string;
  processing_status: string;
  page_count?: number | null;
  slide_count?: number | null;
  sheet_names: string[];
  element_count?: number;
  warnings: string[];
  upload_timestamp?: string;
}

export interface WorkspaceCitation {
  document_id?: string | null;
  document_name?: string | null;
  page?: number | null;
  location?: string | null;
  element_type?: string | null;
  excerpt: string;
  score: number;
}

export interface WorkspaceChatMessage {
  id: number;
  role: "user" | "assistant";
  mode: string;
  content: string;
  citations: WorkspaceCitation[];
  ocr_disclosure?: string | null;
  is_ai_study_aid?: boolean;
  created_at?: string;
}

export interface WorkspaceDetail {
  workspace_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  documents: WorkspaceDocument[];
  history: WorkspaceChatMessage[];
}

export interface LLMProviderStatus {
  configured: boolean;
  enabled?: boolean;
  active?: boolean;
  status?: string;
  model: string;
  base_url: string;
}

export interface HealthInfo {
  status: string;
  local_only?: boolean;
  documents: number;
  chunks: number;
  vector_backend: string;
  pgvector?: { available: boolean; detail: string };
  embeddings?: {
    configured_provider: string;
    configured_model: string;
    onnx_model_ready: boolean;
    sentence_transformers_installed: boolean;
  };
  llm_provider: string;
  gemini?: LLMProviderStatus;
  openrouter?: LLMProviderStatus;
  groq?: LLMProviderStatus;
  freellmapi?: LLMProviderStatus & { last_routed_via?: string | null };
  ollama?: {
    reachable: boolean;
    base_url: string;
    selected_model: string | null;
    configured_model: string;
    installed_models: string[];
    think_mode: boolean;
  };
  stt_provider: string;
  vad_provider?: string;
  tts_provider: string;
  tts_voices_installed?: string;
  ocr?: {
    available: boolean;
    installed_langs: string[];
    configured_langs: string;
  };
  runtime?: {
    memory: {
      total_mb: number;
      available_mb: number;
      swap_total_mb: number;
      swap_used_mb: number;
      process_rss_mb: number;
      low_memory: boolean;
    };
  };
  admin_auth_required: boolean;
  feedback: { up: number; down: number };
}
