import { useState, type FormEvent } from "react";
import { SendHorizontal } from "lucide-react";
import type { UIStrings } from "../i18n";

interface TextComposerProps {
  strings: UIStrings;
  disabled?: boolean;
  onSend: (text: string) => void;
}

export function TextComposer({ strings, disabled, onSend }: TextComposerProps) {
  const [value, setValue] = useState("");

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = value.trim();
    if (!cleaned || disabled) return;
    onSend(cleaned);
    setValue("");
  };

  return (
    <form
      onSubmit={handleSubmit}
      className="nami-card-in mx-auto w-full max-w-2xl rounded-3xl border border-[#D5E2EC] bg-white p-3 shadow-[0_6px_22px_rgba(18,38,58,0.06)]"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <input
          type="text"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          disabled={disabled}
          placeholder={strings.inputPlaceholder}
          className="min-h-[54px] flex-1 rounded-2xl bg-[#F4F8FB] px-4 text-lg text-[#12263A] placeholder:text-[#61788E] focus:bg-white focus:outline-2 focus:outline-[#1B6CA8]"
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          className="inline-flex min-h-[54px] cursor-pointer items-center justify-center gap-2 rounded-2xl bg-[#1B6CA8] px-6 text-lg font-semibold text-white transition-colors hover:bg-[#145485] disabled:cursor-not-allowed disabled:opacity-45"
        >
          <span>{strings.sendButton}</span>
          <SendHorizontal className="h-5 w-5" />
        </button>
      </div>
    </form>
  );
}
