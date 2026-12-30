import { Clock, MessageCircle, Trash2, X } from "lucide-react";
import type { SessionSummary } from "../types";
import type { UIStrings } from "../i18n";

interface HistoryDrawerProps {
  open: boolean;
  sessions: SessionSummary[];
  activeSessionId: string | null;
  strings: UIStrings;
  onClose: () => void;
  onSelect: (sessionId: string) => void;
  onDelete: (sessionId: string) => void;
}

export function HistoryDrawer({
  open,
  sessions,
  activeSessionId,
  strings,
  onClose,
  onSelect,
  onDelete,
}: HistoryDrawerProps) {
  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={strings.historyTitle}
      className="fixed inset-0 z-50 flex justify-end bg-[#12263A]/35 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <aside
        className="nami-card-in flex h-full w-full max-w-sm flex-col bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[#E6EEF5] px-5 py-4">
          <div className="flex items-center gap-2">
            <Clock className="h-5 w-5 text-[#1B6CA8]" />
            <h2 className="text-lg font-bold text-[#12263A]">{strings.historyTitle}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {sessions.length === 0 ? (
            <div className="rounded-2xl bg-[#F4F8FB] p-6 text-center text-base text-[#445B73]">
              {strings.noHistory}
            </div>
          ) : (
            <ul className="space-y-2.5">
              {sessions.map((s) => {
                const active = s.id === activeSessionId;
                return (
                  <li
                    key={s.id}
                    className={`flex items-center gap-2 rounded-2xl border p-2 transition-colors ${
                      active
                        ? "border-[#1B6CA8] bg-[#E6F2FA]"
                        : "border-[#D5E2EC] bg-white hover:bg-[#F4F8FB]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        onSelect(s.id);
                        onClose();
                      }}
                      className="flex min-w-0 flex-1 cursor-pointer items-start gap-2.5 px-2 py-1.5 text-left"
                    >
                      <MessageCircle className="mt-0.5 h-5 w-5 shrink-0 text-[#1B6CA8]" />
                      <div className="min-w-0">
                        <p className="truncate text-base font-semibold text-[#12263A]">
                          {s.title}
                        </p>
                        <p className="text-xs text-[#445B73]">
                          {s.message_count} messages
                        </p>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDelete(s.id)}
                      aria-label="Delete conversation"
                      className="flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-xl text-[#61788E] hover:bg-red-50 hover:text-red-700"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </aside>
    </div>
  );
}
