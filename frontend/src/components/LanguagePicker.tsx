import { Check, ChevronDown, Sparkles, X } from "lucide-react";
import { LANGUAGE_OPTIONS, getLangOption } from "../i18n";
import type { LanguageCode } from "../types";

interface LanguagePickerProps {
  selected: LanguageCode;
  autoDetect?: boolean;
  onToggleAutoDetect?: () => void;
  open: boolean;
  title: string;
  onToggle: () => void;
  onClose: () => void;
  onSelect: (code: LanguageCode) => void;
}

export function LanguagePicker({
  selected,
  autoDetect = false,
  onToggleAutoDetect,
  open,
  title,
  onToggle,
  onClose,
  onSelect,
}: LanguagePickerProps) {
  const current = getLangOption(selected);

  return (
    <>
      <button
        type="button"
        onClick={onToggle}
        aria-haspopup="dialog"
        aria-expanded={open}
        className="flex min-h-[44px] cursor-pointer items-center gap-2 rounded-full border border-[#D5E2EC] bg-white px-3.5 py-2 text-sm font-semibold text-[#12263A] shadow-[0_1px_2px_rgba(18,38,58,0.05)] transition-colors hover:border-[#1B6CA8]/50 hover:bg-[#F4F8FB]"
      >
        {autoDetect ? (
          <>
            <Sparkles className="h-4 w-4 text-[#1B6CA8]" />
            <span>Auto</span>
          </>
        ) : (
          <>
            <span aria-hidden="true" className="text-lg leading-none">
              {current.flag}
            </span>
            <span>{current.nameNative}</span>
          </>
        )}
        <ChevronDown className="h-4 w-4 text-[#445B73]" />
      </button>

      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={title}
          className="fixed inset-0 z-50 flex items-end justify-center bg-[#12263A]/35 p-0 backdrop-blur-[2px] sm:items-center sm:p-4"
          onClick={onClose}
        >
          <div
            className="nami-card-in w-full max-w-lg rounded-t-3xl bg-white p-6 shadow-2xl sm:rounded-3xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-5 flex items-center justify-between">
              <h2 className="text-xl font-bold text-[#12263A]">{title}</h2>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close"
                className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-[#EDF4F9] text-[#12263A] hover:bg-[#DCE9F3]"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {onToggleAutoDetect && (
              <button
                type="button"
                onClick={() => {
                  if (!autoDetect) onToggleAutoDetect();
                  onClose();
                }}
                className={`mb-4 flex w-full cursor-pointer items-center justify-between rounded-2xl border-2 px-4 py-3 text-left transition-colors ${
                  autoDetect
                    ? "border-[#1B6CA8] bg-[#E6F2FA] text-[#12263A]"
                    : "border-[#D5E2EC] bg-[#F8FBFD] text-[#12263A] hover:border-[#1B6CA8]/45"
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <Sparkles className="h-5 w-5 text-[#1B6CA8]" />
                  <div>
                    <p className="text-sm font-bold">Auto-Detect (Multilingual & Code-Mix)</p>
                    <p className="text-xs text-[#445B73]">
                      Supports Hinglish, Tanglish, Teluglish, Kanglish, Benglish & native scripts
                    </p>
                  </div>
                </div>
                {autoDetect && <Check className="h-5 w-5 text-[#1B6CA8]" strokeWidth={2.5} />}
              </button>
            )}

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {LANGUAGE_OPTIONS.map((lang) => {
                const active = !autoDetect && lang.code === selected;
                return (
                  <button
                    key={lang.code}
                    type="button"
                    onClick={() => {
                      if (autoDetect && onToggleAutoDetect) onToggleAutoDetect();
                      onSelect(lang.code);
                      onClose();
                    }}
                    className={`flex min-h-[72px] cursor-pointer flex-col items-start justify-center rounded-2xl border-2 px-4 py-3 text-left transition-colors ${
                      active
                        ? "border-[#1B6CA8] bg-[#E6F2FA] text-[#12263A]"
                        : "border-[#D5E2EC] bg-white text-[#12263A] hover:border-[#1B6CA8]/45 hover:bg-[#F4F8FB]"
                    }`}
                  >
                    <div className="flex w-full items-center justify-between">
                      <span className="text-xl leading-none" aria-hidden="true">
                        {lang.flag}
                      </span>
                      {active && <Check className="h-5 w-5 text-[#1B6CA8]" strokeWidth={2.5} />}
                    </div>
                    <span className="mt-1.5 text-lg font-bold leading-snug">
                      {lang.nameNative}
                    </span>
                    <span className="text-xs text-[#445B73]">{lang.nameEn}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
