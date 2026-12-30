import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  CheckCircle2,
  ClipboardCheck,
  Clock,
  Download,
  FileText,
  Keyboard,
  Mic,
  RotateCcw,
  Sparkles,
  Square,
  Upload,
  Volume2,
  X,
} from "lucide-react";
import {
  deleteSessionApi,
  deleteUnifiedAttachment,
  exportConversation,
  fetchSessionDetail,
  fetchSessions,
  fetchUnifiedAttachments,
  sendChatMessage,
  sendFeedback,
  uploadUnifiedAttachments,
} from "./api";
import { AnswerCard } from "./components/AnswerCard";
import { AdminPortal } from "./components/AdminPortal";
import { HistoryDrawer } from "./components/HistoryDrawer";
import { LanguagePicker } from "./components/LanguagePicker";
import { MicButton } from "./components/MicButton";
import { ReadinessWorkspace } from "./components/ReadinessWorkspace";
import { TextComposer } from "./components/TextComposer";
import { useAudioPlayer } from "./hooks/useAudioPlayer";
import { useVoiceRecorder } from "./hooks/useVoiceRecorder";
import { UI_STRINGS, getLangOption } from "./i18n";
import type { ChatMessage, LanguageCode, SessionSummary, UnifiedAttachment, VoiceState } from "./types";

function NamiMark() {
  return (
    <span
      aria-hidden="true"
      className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#1B6CA8] text-white shadow-sm"
    >
      <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="2.1">
        <path d="M4 13c2.5-5 5.5-5 8 0s5.5 5 8 0" strokeLinecap="round" />
        <path d="M6.5 17.5c2-3 3.8-3 5.5 0s3.5 3 5.5 0" strokeLinecap="round" opacity="0.7" />
        <circle cx="12" cy="6.5" r="2" fill="currentColor" stroke="none" />
      </svg>
    </span>
  );
}

export default function App() {
  const [route, setRoute] = useState<"home" | "admin">(
    window.location.pathname === "/admin" ? "admin" : "home"
  );
  const [language, setLanguage] = useState<LanguageCode>(() => {
    const saved = localStorage.getItem("nami_lang") as LanguageCode | null;
    return saved && saved in UI_STRINGS ? saved : "hi";
  });
  const [mode, setMode] = useState<"voice" | "text">("voice");
  const [langPickerOpen, setLangPickerOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [readinessOpen, setReadinessOpen] = useState(false);

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [workspaceId, setWorkspaceId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [uploadedDocs, setUploadedDocs] = useState<UnifiedAttachment[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadBanner, setUploadBanner] = useState<string | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [isThinking, setIsThinking] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const endRef = useRef<HTMLDivElement | null>(null);
  const strings = UI_STRINGS[language];
  const langOption = getLangOption(language);

  const player = useAudioPlayer();

  const navigate = useCallback((target: "home" | "admin") => {
    const path = target === "admin" ? "/admin" : "/";
    if (window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }
    setRoute(target);
    window.scrollTo({ top: 0 });
  }, []);

  useEffect(() => {
    const onPop = () => {
      setRoute(window.location.pathname === "/admin" ? "admin" : "home");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    localStorage.setItem("nami_lang", language);
    document.documentElement.lang = language;
    document.title = strings.heading;
  }, [language, strings.heading]);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await fetchSessions();
      setSessions(list);
    } catch {
      // keep silent when backend is starting
    }
  }, []);

  useEffect(() => {
    refreshSessions();
  }, [refreshSessions]);

  const askQuestion = useCallback(
    async (
      rawQuestion: string,
      opts?: { simplify?: boolean; previousAnswer?: string }
    ) => {
      const question = rawQuestion.trim();
      if (!question || isThinking) return;

      player.stop();
      setErrorBanner(null);
      setIsThinking(true);

      const tempUserId = Date.now();
      setMessages((prev) => [
        ...prev,
        {
          id: tempUserId,
          role: "user",
          content: question,
          language,
          grounded: true,
          sources: [],
        },
      ]);

      try {
        const res = await sendChatMessage({
          session_id: sessionId,
          question,
          language,
          simplify: Boolean(opts?.simplify),
          previous_answer: opts?.previousAnswer ?? null,
          workspace_id: workspaceId,
        });
        setSessionId(res.session_id);
        if (res.workspace_id) setWorkspaceId(res.workspace_id);

        const assistantMsg: ChatMessage = {
          id: res.message_id,
          role: "assistant",
          content: res.answer,
          language: res.reply_language,
          grounded: res.grounded,
          sources: res.sources || [],
          provider: res.provider,
          feedback: null,
          grounding_layer: res.grounding_layer,
          approved_sources: res.approved_sources || [],
          citizen_sources: res.citizen_sources || [],
          request_category: res.request_category,
          general_knowledge_notice: res.general_knowledge_notice ?? null,
          clarification_question: res.clarification_question ?? null,
          next_action: res.next_action ?? null,
          checklist_items: res.checklist_items || [],
          readiness_summary: res.readiness_summary ?? null,
          case_file_summary: res.case_file_summary ?? null,
        };
        setMessages((prev) => [...prev, assistantMsg]);
        refreshSessions();

        // Automatically read the answer aloud using natural Indian voice
        const spokenLocale = getLangOption(
          (res.reply_language in UI_STRINGS ? res.reply_language : language) as LanguageCode
        ).speechLocale;
        player.speak(res.answer, res.reply_language || language, spokenLocale, Boolean(opts?.simplify));
      } catch (err) {
        setErrorBanner(
          err instanceof Error ? err.message : "Could not connect to NAMI server."
        );
      } finally {
        setIsThinking(false);
        setTimeout(() => endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }), 120);
      }
    },
    [isThinking, language, sessionId, workspaceId, player, refreshSessions]
  );

  const recorder = useVoiceRecorder({
    locale: langOption.speechLocale,
    languageCode: language,
    onFinalTranscript: (transcript) => {
      askQuestion(transcript);
    },
    onError: (code) => {
      if (code === "microphone-permission-denied" || code === "mic-unavailable") {
        setErrorBanner(strings.micErrorFallback);
        setMode("text");
      } else {
        setErrorBanner(strings.micErrorFallback);
      }
    },
  });

  const voiceState: VoiceState = recorder.isListening
    ? "listening"
    : isThinking
      ? "thinking"
      : player.isSpeaking
        ? "speaking"
        : "idle";

  const handleMicPress = () => {
    setErrorBanner(null);
    if (recorder.isListening) {
      recorder.stop();
      return;
    }
    if (player.isSpeaking) {
      player.stop();
      return;
    }
    if (isThinking) return;
    recorder.start();
  };

  const handleNewConversation = () => {
    player.stop();
    recorder.stop();
    setSessionId(null);
    setWorkspaceId(null);
    setMessages([]);
    setUploadedDocs([]);
    setUploadBanner(null);
    setErrorBanner(null);
  };

  const handleUploadFiles = async (e: ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    e.target.value = "";

    const activeSid = sessionId || Math.random().toString(36).slice(2, 14);
    setIsUploading(true);
    setErrorBanner(null);
    setUploadBanner(null);

    try {
      const res = await uploadUnifiedAttachments(activeSid, files, language);
      setSessionId(res.session_id);
      if (res.workspace_id) setWorkspaceId(res.workspace_id);
      setUploadedDocs(res.attachments || []);
      setUploadBanner(strings.uploadReadyMessage);
      refreshSessions();
      if (res.errors && res.errors.length > 0) {
        setErrorBanner(res.errors.join(" | "));
      }
      // Speak confirmation aloud clearly in the user's language
      player.speak(strings.uploadReadyMessage, language, langOption.speechLocale);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleRemoveDoc = async (docId: string) => {
    if (!sessionId) return;
    try {
      await deleteUnifiedAttachment(sessionId, docId);
      setUploadedDocs((prev) => prev.filter((d) => d.id !== docId));
      if (uploadedDocs.length <= 1) {
        setUploadBanner(null);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Could not remove document.");
    }
  };

  const latestAssistant = [...messages].reverse().find((m) => m.role === "assistant");
  const latestUser = [...messages].reverse().find((m) => m.role === "user");

  const handleListenAgain = () => {
    if (!latestAssistant) return;
    if (player.isSpeaking) {
      player.stop();
      return;
    }
    const locale = getLangOption(
      (latestAssistant.language in UI_STRINGS ? latestAssistant.language : language) as LanguageCode
    ).speechLocale;
    player.speak(latestAssistant.content, latestAssistant.language || language, locale);
  };

  const handleExplainSimpler = () => {
    if (!latestAssistant || !latestUser) return;
    askQuestion(latestUser.content, {
      simplify: true,
      previousAnswer: latestAssistant.content,
    });
  };

  const handleFeedback = async (messageId: number, rating: "up" | "down") => {
    setMessages((prev) =>
      prev.map((m) => (m.id === messageId ? { ...m, feedback: rating } : m))
    );
    try {
      await sendFeedback(messageId, rating);
    } catch {
      // ignore transient network errors
    }
  };

  const handleSelectSession = async (sid: string) => {
    player.stop();
    try {
      const [detail, attRes] = await Promise.all([
        fetchSessionDetail(sid),
        fetchUnifiedAttachments(sid),
      ]);
      setSessionId(detail.id);
      setWorkspaceId(attRes.workspace_id || null);
      setMessages(detail.messages || []);
      setUploadedDocs(attRes.attachments || []);
      setUploadBanner((attRes.attachments || []).length > 0 ? strings.uploadReadyMessage : null);
      setErrorBanner(null);
    } catch {
      setErrorBanner("Could not load that conversation.");
    }
  };

  const handleDeleteSession = async (sid: string) => {
    try {
      await deleteSessionApi(sid);
      if (sid === sessionId) handleNewConversation();
      refreshSessions();
    } catch {
      // ignore
    }
  };

  const handleExport = async (format: "pdf" | "txt") => {
    if (messages.length === 0) return;
    try {
      const blob = await exportConversation({
        session_id: sessionId,
        title: messages[0]?.content.slice(0, 60) || "NAMI Conversation",
        language,
        format,
        messages,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `nami-conversation.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      setErrorBanner("Could not export conversation right now.");
    }
  };

  if (route === "admin") {
    return <AdminPortal onBack={() => navigate("home")} />;
  }

  return (
    <div className="flex min-h-screen flex-col bg-[#F4F8FB]">
      {/* Minimal, calm top bar */}
      <header className="sticky top-0 z-30 border-b border-[#E3ECF3] bg-[#F4F8FB]/92 backdrop-blur-md">
        <div className="mx-auto flex max-w-4xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <button
            type="button"
            onClick={handleNewConversation}
            className="flex cursor-pointer items-center gap-2.5 text-left"
          >
            <NamiMark />
            <span className="text-xl font-bold tracking-tight text-[#12263A]">
              NAMI
            </span>
          </button>

          <div className="flex items-center gap-2">
            {sessionId && (
              <button
                type="button"
                onClick={() => setReadinessOpen(true)}
                aria-label="Open service readiness and case file"
                className="inline-flex min-h-[46px] cursor-pointer items-center gap-1.5 rounded-full border border-[#1E7D5A]/35 bg-[#E6F4EE] px-3.5 text-sm font-semibold text-[#176448] hover:bg-[#D7ECE3]"
              >
                <ClipboardCheck className="h-4 w-4" />
                <span className="hidden sm:inline">Readiness</span>
              </button>
            )}
            <LanguagePicker
              selected={language}
              open={langPickerOpen}
              title={strings.langPickerTitle}
              onToggle={() => setLangPickerOpen((v) => !v)}
              onClose={() => setLangPickerOpen(false)}
              onSelect={(code) => setLanguage(code)}
            />
            <button
              type="button"
              onClick={() => {
                refreshSessions();
                setHistoryOpen(true);
              }}
              aria-label={strings.historyTitle}
              className="flex h-[46px] w-[46px] cursor-pointer items-center justify-center rounded-full border border-[#D5E2EC] bg-white text-[#12263A] shadow-[0_1px_2px_rgba(18,38,58,0.05)] hover:border-[#1B6CA8]/50 hover:bg-[#EDF4F9]"
            >
              <Clock className="h-5 w-5" />
            </button>
          </div>
        </div>
      </header>

      {/* One unified voice-first assistant — no mode switcher */}
      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 pt-6 pb-10 sm:px-6 sm:pt-9">
        {/* Heading + Mic Focal Area */}
        <section className="text-center">
          <h1 className="mx-auto max-w-2xl text-[1.78rem] font-bold leading-[1.28] text-[#12263A] sm:text-[2.3rem]">
            {strings.heading}
          </h1>
          <p className="mx-auto mt-2.5 max-w-xl text-base leading-relaxed text-[#445B73] sm:text-lg">
            Ask anything by voice or text — government services, general questions, or attach a file to explain.
          </p>

          {/* Optional file attachment inside the same conversation */}
          <div className="mx-auto mt-6 max-w-xl rounded-3xl border-2 border-dashed border-[#1B6CA8]/35 bg-white p-5 shadow-[0_4px_18px_rgba(18,38,58,0.04)]">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.doc,.pptx,.ppt,.xlsx,.xls,.csv,.ods,.odt,.rtf,.txt,.md,.html,.xml,.json,.jsonl,.yaml,.yml,.png,.jpg,.jpeg,.webp,.tiff,.bmp,.py,.js,.ts,.jsx,.tsx,.java,.c,.cpp,.h,.sql,.sh,.css,.scss,.zip"
              onChange={handleUploadFiles}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              className="inline-flex min-h-[54px] cursor-pointer items-center justify-center gap-2.5 rounded-full bg-[#1E7D5A] px-7 text-lg font-semibold text-white shadow-sm transition-colors hover:bg-[#176448] disabled:opacity-60"
            >
              <Upload className="h-5 w-5" />
              {isUploading ? strings.uploadingLabel : "Attach File (Optional)"}
            </button>
            <p className="mt-2 text-sm text-[#445B73]">
              PDF, Word, Excel, Slides, Photos, Notes, JSON, Code, or ZIP — or just speak below.
            </p>

            {uploadedDocs.length > 0 && (
              <>
                <div className="mt-4 flex flex-wrap justify-center gap-2">
                  {uploadedDocs.map((doc) => (
                    <span
                      key={doc.id}
                      title={doc.warnings && doc.warnings.length > 0 ? doc.warnings.join(" | ") : doc.status}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#1E7D5A]/25 bg-[#E6F4EE] px-3.5 py-1.5 text-sm font-semibold text-[#176448]"
                    >
                      <FileText className="h-4 w-4 shrink-0" />
                      <span className="max-w-[180px] truncate">{doc.filename}</span>
                      {doc.status === "OCR_TEXT_EXTRACTED" && (
                        <span className="rounded-full bg-white px-1.5 py-0.5 text-[10px] font-bold text-[#145485]">
                          OCR
                        </span>
                      )}
                      <button
                        type="button"
                        onClick={() => handleRemoveDoc(doc.id)}
                        aria-label={`Remove ${doc.filename}`}
                        className="ml-0.5 flex h-5 w-5 cursor-pointer items-center justify-center rounded-full hover:bg-[#176448]/15"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </span>
                  ))}
                </div>
                <div className="mt-3 flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    disabled={isThinking}
                    onClick={() => askQuestion("Summarize my uploaded documents")}
                    className="cursor-pointer rounded-full border border-[#D5E2EC] bg-[#F4F8FB] px-3.5 py-1.5 text-xs font-semibold text-[#12263A] hover:bg-[#E6F2FA]"
                  >
                    Summarize
                  </button>
                  <button
                    type="button"
                    disabled={isThinking}
                    onClick={() => askQuestion("Find key points in my uploaded documents")}
                    className="cursor-pointer rounded-full border border-[#D5E2EC] bg-[#F4F8FB] px-3.5 py-1.5 text-xs font-semibold text-[#12263A] hover:bg-[#E6F2FA]"
                  >
                    Key points
                  </button>
                  {uploadedDocs.length >= 2 && (
                    <button
                      type="button"
                      disabled={isThinking}
                      onClick={() => askQuestion("Compare all my uploaded documents")}
                      className="cursor-pointer rounded-full border border-[#1B6CA8]/30 bg-[#E6F2FA] px-3.5 py-1.5 text-xs font-semibold text-[#145485] hover:bg-[#D5E9F7]"
                    >
                      Compare files
                    </button>
                  )}
                </div>
              </>
            )}

            {uploadBanner && (
              <div
                role="status"
                aria-live="polite"
                className="nami-card-in mt-4 flex items-center justify-center gap-2 rounded-2xl bg-[#E6F4EE] px-4 py-3 text-base font-semibold text-[#176448]"
              >
                <CheckCircle2 className="h-5 w-5 shrink-0" />
                <span>{uploadBanner}</span>
              </div>
            )}
          </div>

          {/* Voice / Text Mode Switch */}
          <div className="mt-5 inline-flex rounded-full border border-[#D5E2EC] bg-white p-1 shadow-[0_1px_2px_rgba(18,38,58,0.04)]">
            <button
              type="button"
              onClick={() => setMode("voice")}
              className={`inline-flex min-h-[42px] cursor-pointer items-center gap-2 rounded-full px-5 text-base font-semibold transition-colors ${
                mode === "voice"
                  ? "bg-[#1B6CA8] text-white"
                  : "text-[#445B73] hover:text-[#12263A]"
              }`}
            >
              <Mic className="h-4 w-4" />
              {strings.voiceMode}
            </button>
            <button
              type="button"
              onClick={() => {
                if (recorder.isListening) recorder.stop();
                setMode("text");
              }}
              className={`inline-flex min-h-[42px] cursor-pointer items-center gap-2 rounded-full px-5 text-base font-semibold transition-colors ${
                mode === "text"
                  ? "bg-[#1B6CA8] text-white"
                  : "text-[#445B73] hover:text-[#12263A]"
              }`}
            >
              <Keyboard className="h-4 w-4" />
              {strings.textMode}
            </button>
          </div>

          {/* Iconic Mic Button OR Large Text Input */}
          <div className="mt-5">
            {mode === "voice" ? (
              <MicButton
                state={voiceState}
                strings={strings}
                onPress={handleMicPress}
                interimText={recorder.interimText}
              />
            ) : (
              <div className="space-y-4 pt-2">
                <TextComposer
                  strings={strings}
                  disabled={isThinking}
                  onSend={(q) => askQuestion(q)}
                />
                {isThinking && (
                  <p className="text-base font-semibold text-[#1B6CA8]">
                    {strings.micThinking}
                  </p>
                )}
              </div>
            )}
          </div>
        </section>

        {errorBanner && (
          <div
            role="alert"
            className="nami-card-in mt-5 rounded-2xl border border-[#E3C18D] bg-[#FDF3E4] px-4 py-3 text-center text-base font-medium text-[#8A510F]"
          >
            {errorBanner}
          </div>
        )}

        {/* Conversation turns */}
        {messages.length > 0 && (
          <section className="mt-8 space-y-5" aria-label="Conversation">
            {messages.map((msg, idx) => {
              if (msg.role === "user") {
                return (
                  <div key={`${msg.id}-${idx}`} className="flex justify-end">
                    <div className="max-w-[88%] rounded-3xl rounded-tr-lg bg-[#1B6CA8] px-5 py-3.5 text-lg font-medium text-white shadow-sm sm:text-[1.15rem]">
                      <span className="sr-only">{strings.youAsked}: </span>
                      {msg.content}
                    </div>
                  </div>
                );
              }
              return (
                <AnswerCard
                  key={`${msg.id}-${idx}`}
                  message={msg}
                  strings={strings}
                  onFeedback={handleFeedback}
                  onOpenReadiness={() => setReadinessOpen(true)}
                  isLatest={latestAssistant?.id === msg.id}
                />
              );
            })}

            {/* THREE BIG REQUESTED ACTION BUTTONS BELOW THE ANSWER */}
            {latestAssistant && !isThinking && (
              <div className="grid grid-cols-1 gap-3 pt-1 sm:grid-cols-3">
                <button
                  type="button"
                  onClick={handleListenAgain}
                  className="inline-flex min-h-[58px] cursor-pointer items-center justify-center gap-2 rounded-2xl bg-[#1E7D5A] px-4 py-3 text-lg font-semibold text-white shadow-sm transition-colors hover:bg-[#176448] active:scale-[0.99]"
                >
                  {player.isSpeaking ? (
                    <>
                      <Square className="h-5 w-5 fill-white" />
                      {strings.stopSpeaking}
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-5 w-5" />
                      {strings.listenAgain}
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={handleExplainSimpler}
                  className="inline-flex min-h-[58px] cursor-pointer items-center justify-center gap-2 rounded-2xl bg-[#1B6CA8] px-4 py-3 text-lg font-semibold text-white shadow-sm transition-colors hover:bg-[#145485] active:scale-[0.99]"
                >
                  <Sparkles className="h-5 w-5" />
                  {strings.explainSimpler}
                </button>

                <button
                  type="button"
                  onClick={handleNewConversation}
                  className="inline-flex min-h-[58px] cursor-pointer items-center justify-center gap-2 rounded-2xl border-2 border-[#D5E2EC] bg-white px-4 py-3 text-lg font-semibold text-[#12263A] transition-colors hover:border-[#1B6CA8]/50 hover:bg-[#EDF4F9] active:scale-[0.99]"
                >
                  <RotateCcw className="h-5 w-5" />
                  {strings.newConversation}
                </button>
              </div>
            )}

            <div ref={endRef} />
          </section>
        )}
      </main>

      {/* Quiet, dignified footer */}
      <footer className="border-t border-[#E3ECF3] bg-white/70 px-4 py-4">
        <div className="mx-auto flex max-w-3xl flex-col items-center justify-between gap-3 text-sm text-[#445B73] sm:flex-row">
          <p className="text-center sm:text-left">{strings.groundingFootnote}</p>

          <div className="flex flex-wrap items-center justify-center gap-2">
            {messages.length > 0 && (
              <>
                <button
                  type="button"
                  onClick={() => handleExport("pdf")}
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-full border border-[#D5E2EC] bg-white px-3 py-1 text-xs font-semibold text-[#12263A] hover:bg-[#F4F8FB]"
                >
                  <Download className="h-3.5 w-3.5" />
                  {strings.exportPdf}
                </button>
                <button
                  type="button"
                  onClick={() => handleExport("txt")}
                  className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-full border border-[#D5E2EC] bg-white px-3 py-1 text-xs font-semibold text-[#12263A] hover:bg-[#F4F8FB]"
                >
                  <FileText className="h-3.5 w-3.5" />
                  {strings.exportText}
                </button>
              </>
            )}
            <button
              type="button"
              onClick={() => navigate("admin")}
              className="min-h-[36px] cursor-pointer rounded-full px-3 py-1 text-xs font-semibold text-[#445B73] underline-offset-2 hover:text-[#1B6CA8] hover:underline"
            >
              {strings.adminLabel}
            </button>
          </div>
        </div>
      </footer>

      <HistoryDrawer
        open={historyOpen}
        sessions={sessions}
        activeSessionId={sessionId}
        strings={strings}
        onClose={() => setHistoryOpen(false)}
        onSelect={handleSelectSession}
        onDelete={handleDeleteSession}
      />

      <ReadinessWorkspace
        open={readinessOpen}
        sessionId={sessionId}
        onClose={() => setReadinessOpen(false)}
      />
    </div>
  );
}
