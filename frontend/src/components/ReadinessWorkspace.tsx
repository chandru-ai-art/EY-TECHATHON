import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Download,
  FileCheck2,
  FileText,
  FolderOpen,
  ShieldAlert,
  X,
} from "lucide-react";
import {
  confirmSessionDocument,
  downloadCaseFileExport,
  generateCaseFile,
} from "../api";
import type { CaseFile } from "../types";

interface ReadinessWorkspaceProps {
  open: boolean;
  sessionId: string | null;
  onClose: () => void;
}

type TabKey = "progress" | "checklist" | "evidence" | "casefile" | "export";

export function ReadinessWorkspace({
  open,
  sessionId,
  onClose,
}: ReadinessWorkspaceProps) {
  const [tab, setTab] = useState<TabKey>("progress");
  const [caseFile, setCaseFile] = useState<CaseFile | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState<"json" | "pdf" | null>(null);

  const loadData = useCallback(async () => {
    if (!sessionId) return;
    setLoading(true);
    setError(null);
    try {
      const cf = await generateCaseFile(sessionId);
      setCaseFile(cf);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load readiness report.");
    } finally {
      setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    if (open && sessionId) {
      loadData();
    }
  }, [open, sessionId, loadData]);

  const handleConfirmDoc = async (docId: number, confirmed: boolean) => {
    if (!sessionId) return;
    setError(null);
    try {
      await confirmSessionDocument(sessionId, docId, confirmed);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update document status.");
    }
  };

  const handleDownload = async (format: "json" | "pdf") => {
    if (!sessionId) return;
    setExporting(format);
    setError(null);
    try {
      const blob = await downloadCaseFileExport(sessionId, format);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `nami-case-file.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Download failed.");
    } finally {
      setExporting(null);
    }
  };

  if (!open) return null;

  const tabs: Array<{ key: TabKey; label: string }> = [
    { key: "progress", label: "1. Progress" },
    { key: "checklist", label: "2. Checklist" },
    { key: "evidence", label: "3. Documents" },
    { key: "casefile", label: "4. Case File" },
    { key: "export", label: "5. Download & Referral" },
  ];

  const readiness = caseFile?.readiness;
  const items = caseFile?.document_checklist.all_items ?? [];
  const evidence = caseFile?.document_evidence ?? [];
  const mockApp = caseFile?.mock_application;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Citizen Service Readiness Workspace"
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#12263A]/45 p-2 backdrop-blur-[2px] sm:p-5"
      onClick={onClose}
    >
      <div
        className="nami-card-in flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-3xl bg-[#F4F8FB] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top bar */}
        <div className="flex items-center justify-between border-b border-[#D5E2EC] bg-white px-5 py-4">
          <div className="flex items-center gap-2.5">
            <ClipboardCheck className="h-6 w-6 text-[#1B6CA8]" />
            <div>
              <h2 className="text-lg font-bold text-[#12263A] sm:text-xl">
                Service Readiness &amp; Case File
              </h2>
              <p className="text-xs text-[#445B73]">
                Preparation summary only — NOT an official eligibility or approval decision
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close readiness workspace"
            className="flex h-11 w-11 cursor-pointer items-center justify-center rounded-full bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* 5 Accessible Tabs */}
        <nav
          aria-label="Readiness sections"
          className="flex gap-2 overflow-x-auto border-b border-[#D5E2EC] bg-white px-4 py-2.5"
        >
          {tabs.map((t) => (
            <button
              key={t.key}
              type="button"
              onClick={() => setTab(t.key)}
              className={`min-h-[42px] shrink-0 cursor-pointer rounded-full px-4 text-sm font-semibold transition-colors ${
                tab === t.key
                  ? "bg-[#1B6CA8] text-white"
                  : "bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>

        {/* Scrollable Content */}
        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {!sessionId ? (
            <div className="rounded-2xl border border-[#D5E2EC] bg-white p-6 text-center text-base text-[#445B73]">
              Start a conversation or upload a document first to view your readiness summary.
            </div>
          ) : loading ? (
            <div className="rounded-2xl border border-[#D5E2EC] bg-white p-8 text-center text-base font-medium text-[#1B6CA8]">
              Preparing readiness summary…
            </div>
          ) : error ? (
            <div
              role="alert"
              className="rounded-2xl border border-red-200 bg-red-50 p-4 text-sm font-medium text-red-800"
            >
              {error}
            </div>
          ) : caseFile ? (
            <>
              {/* Authority Disclaimer Banner */}
              <div className="flex items-start gap-2.5 rounded-2xl border border-[#E3C18D] bg-[#FDF3E4] px-4 py-3 text-xs font-semibold text-[#8A510F] sm:text-sm">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{caseFile.authority_disclaimer}</span>
              </div>

              {/* Screen 1 — Journey Progress */}
              {tab === "progress" && readiness && (
                <section className="space-y-4">
                  <div className="rounded-2xl border border-[#D5E2EC] bg-white p-5">
                    <p className="text-xs font-semibold uppercase tracking-wide text-[#445B73]">
                      Service Pathway
                    </p>
                    <p className="mt-1 text-lg font-bold text-[#12263A]">
                      {caseFile.citizen_request.selected_service_pathway}
                    </p>
                    <p className="mt-1 text-sm text-[#445B73]">
                      Case Status: <strong>{caseFile.case_status}</strong>
                    </p>
                    <p className="mt-3 rounded-xl bg-[#EDF4F9] px-3.5 py-2.5 text-sm font-medium text-[#12263A]">
                      Next recommended step: {caseFile.recommendations.recommended_next_action}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {[
                      { label: "Requirements known", val: readiness.requirements_known },
                      { label: "Satisfied (prep)", val: readiness.requirements_satisfied },
                      { label: "Needs info / unknown", val: readiness.requirements_unknown + readiness.requirements_ambiguous },
                      { label: "Documents required", val: readiness.documents_required },
                      { label: "Documents provided", val: readiness.documents_provided },
                      { label: "Awaiting confirmation", val: readiness.facts_awaiting_confirmation + readiness.documents_needing_verification },
                    ].map((stat) => (
                      <div
                        key={stat.label}
                        className="rounded-2xl border border-[#D5E2EC] bg-white p-4"
                      >
                        <p className="text-xs text-[#445B73]">{stat.label}</p>
                        <p className="mt-1 text-2xl font-bold text-[#12263A]">{stat.val}</p>
                      </div>
                    ))}
                  </div>

                  <div className="rounded-2xl border border-[#D5E2EC] bg-white p-4 text-sm text-[#445B73]">
                    {readiness.preparation_note}
                  </div>
                </section>
              )}

              {/* Screen 2 — Personalized Checklist */}
              {tab === "checklist" && (
                <section className="space-y-3">
                  {items.length === 0 ? (
                    <div className="rounded-2xl border border-[#D5E2EC] bg-white p-6 text-center text-base text-[#445B73]">
                      No organizer-approved service checklist is active yet. Uploaded documents remain saved in the Documents tab.
                    </div>
                  ) : (
                    items.map((item) => (
                      <div
                        key={item.checklist_item_id}
                        className="rounded-2xl border border-[#D5E2EC] bg-white p-4"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="text-base font-bold text-[#12263A]">
                            {item.document_type}
                          </h3>
                          <div className="flex flex-wrap gap-1.5 text-xs font-semibold">
                            <span className="rounded-full bg-[#EDF4F9] px-2.5 py-0.5 text-[#1B6CA8]">
                              {item.requirement_status}
                            </span>
                            <span className="rounded-full bg-[#E6F4EE] px-2.5 py-0.5 text-[#176448]">
                              {item.evidence_status}
                            </span>
                          </div>
                        </div>
                        <p className="mt-1 text-sm text-[#445B73]">{item.explanation}</p>
                        <p className="mt-1.5 text-sm font-medium text-[#12263A]">
                          Next: {item.next_action}
                        </p>
                        <p className="mt-1 text-xs text-[#61788E]">
                          Source: {item.source_document_id} (v{item.source_version}
                          {item.source_page ? `, p.${item.source_page}` : ""})
                        </p>
                      </div>
                    ))
                  )}
                </section>
              )}

              {/* Screen 3 — Document Evidence */}
              {tab === "evidence" && (
                <section className="space-y-3">
                  {evidence.length === 0 ? (
                    <div className="rounded-2xl border border-[#D5E2EC] bg-white p-6 text-center text-base text-[#445B73]">
                      <FolderOpen className="mx-auto mb-2 h-8 w-8 text-[#445B73]" />
                      No citizen documents uploaded in this session yet.
                    </div>
                  ) : (
                    evidence.map((ev) => (
                      <div
                        key={ev.doc_id}
                        className="rounded-2xl border border-[#D5E2EC] bg-white p-4"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <FileText className="h-5 w-5 text-[#1B6CA8]" />
                            <span className="text-base font-bold text-[#12263A]">
                              {ev.filename}
                            </span>
                          </div>
                          <span
                            className={`rounded-full px-3 py-0.5 text-xs font-semibold ${
                              ev.user_confirmed
                                ? "bg-[#E6F4EE] text-[#176448]"
                                : ev.evidence_status === "MISMATCH"
                                  ? "bg-red-50 text-red-700"
                                  : "bg-[#FDF3E4] text-[#8A510F]"
                            }`}
                          >
                            {ev.evidence_status}
                          </span>
                        </div>

                        <div className="mt-2 flex flex-wrap gap-3 text-xs text-[#445B73]">
                          <span>Type: {ev.extracted_doc_type || "Unclassified"}</span>
                          <span>OCR: {ev.ocr_status}</span>
                          <span>Confirmed: {ev.user_confirmed ? "Yes" : "No"}</span>
                          {ev.matched_requirement_id && (
                            <span>Matched req: {ev.matched_requirement_id}</span>
                          )}
                        </div>

                        {ev.mismatch_reason && (
                          <p className="mt-2 flex items-center gap-1.5 text-sm font-medium text-red-700">
                            <AlertTriangle className="h-4 w-4 shrink-0" />
                            {ev.mismatch_reason}
                          </p>
                        )}

                        <div className="mt-3 flex flex-wrap gap-2">
                          <button
                            type="button"
                            onClick={() => handleConfirmDoc(ev.doc_id, true)}
                            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full bg-[#1E7D5A] px-4 text-sm font-semibold text-white hover:bg-[#176448]"
                          >
                            <CheckCircle2 className="h-4 w-4" />
                            Confirm document details
                          </button>
                          <button
                            type="button"
                            onClick={() => handleConfirmDoc(ev.doc_id, false)}
                            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-full border border-[#D5E2EC] bg-white px-4 text-sm font-semibold text-[#12263A] hover:bg-[#F4F8FB]"
                          >
                            Mark needs review
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </section>
              )}

              {/* Screen 4 — Case File Preview */}
              {tab === "casefile" && (
                <section className="space-y-3 rounded-2xl border border-[#D5E2EC] bg-white p-5 text-sm text-[#12263A]">
                  <div className="flex items-center justify-between">
                    <h3 className="text-base font-bold">
                      Case File ID: {caseFile.case_file_id}
                    </h3>
                    <span className="rounded-full bg-[#EDF4F9] px-3 py-0.5 text-xs font-semibold text-[#1B6CA8]">
                      {caseFile.case_status}
                    </span>
                  </div>
                  <p>
                    <strong>Service Pathway:</strong>{" "}
                    {caseFile.citizen_request.selected_service_pathway}
                  </p>
                  <p>
                    <strong>Confirmed Facts:</strong>{" "}
                    {Object.keys(caseFile.collected_information.confirmed_facts).length > 0
                      ? JSON.stringify(caseFile.collected_information.confirmed_facts)
                      : "None"}
                  </p>
                  <p>
                    <strong>Missing Facts:</strong>{" "}
                    {caseFile.collected_information.missing_facts.join(", ") || "None"}
                  </p>
                  <div>
                    <strong>Evaluated Requirements ({caseFile.requirements.length}):</strong>
                    {caseFile.requirements.length === 0 ? (
                      <p className="mt-1 text-[#445B73]">
                        Unavailable — no approved requirements loaded yet.
                      </p>
                    ) : (
                      <ul className="mt-1 list-disc space-y-1 pl-5">
                        {caseFile.requirements.map((r) => (
                          <li key={r.requirement_id}>
                            <strong>{r.requirement_id}</strong> [{r.requirement_status}] —{" "}
                            {r.explanation} ({r.source_references.join(", ")})
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <p>
                    <strong>Next Action:</strong>{" "}
                    {caseFile.recommendations.recommended_next_action}
                  </p>
                </section>
              )}

              {/* Screen 5 — Download & Referral */}
              {tab === "export" && mockApp && (
                <section className="space-y-4">
                  <div className="rounded-2xl border border-[#D5E2EC] bg-white p-5">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <span className="rounded-full bg-[#FDF3E4] px-3 py-1 text-xs font-bold text-[#8A510F]">
                        {mockApp.mock_banner}
                      </span>
                      <span className="text-xs text-[#445B73]">
                        Generated: {new Date(caseFile.generated_at).toLocaleString()}
                      </span>
                    </div>

                    <h3 className="text-base font-bold text-[#12263A]">
                      Mock Application &amp; Referral Summary
                    </h3>
                    <p className="mt-1 text-sm text-[#445B73]">
                      Pathway: {mockApp.identified_service_pathway}
                    </p>
                    <p className="mt-1 text-sm text-[#12263A]">
                      Recommended step: {mockApp.recommended_next_step}
                    </p>
                    <p className="mt-2 text-xs text-[#445B73]">
                      {mockApp.referral_disclosure}
                    </p>

                    {mockApp.approved_referral_details.length > 0 && (
                      <ul className="mt-3 space-y-2">
                        {mockApp.approved_referral_details.map((ref) => (
                          <li
                            key={ref.condition_id}
                            className="rounded-xl bg-[#E6F4EE] px-3.5 py-2.5 text-sm text-[#176448]"
                          >
                            <strong>{ref.approved_channel}</strong> — {ref.description} (Source:{" "}
                            {ref.source_document_id} v{ref.source_version})
                          </li>
                        ))}
                      </ul>
                    )}

                    <div className="mt-5 flex flex-wrap gap-3">
                      <button
                        type="button"
                        onClick={() => handleDownload("pdf")}
                        disabled={exporting !== null}
                        className="inline-flex min-h-[48px] cursor-pointer items-center gap-2 rounded-full bg-[#1B6CA8] px-5 text-base font-semibold text-white hover:bg-[#145485] disabled:opacity-50"
                      >
                        <Download className="h-5 w-5" />
                        {exporting === "pdf" ? "Generating PDF…" : "Download Case File PDF"}
                      </button>

                      <button
                        type="button"
                        onClick={() => handleDownload("json")}
                        disabled={exporting !== null}
                        className="inline-flex min-h-[48px] cursor-pointer items-center gap-2 rounded-full border border-[#D5E2EC] bg-white px-5 text-base font-semibold text-[#12263A] hover:bg-[#F4F8FB] disabled:opacity-50"
                      >
                        <FileCheck2 className="h-5 w-5" />
                        {exporting === "json" ? "Exporting JSON…" : "Download JSON"}
                      </button>
                    </div>
                  </div>
                </section>
              )}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
