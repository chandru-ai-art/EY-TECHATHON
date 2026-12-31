import { useCallback, useEffect, useState } from "react";
import {
  deleteAllUserData,
  deleteMemory,
  fetchMemories,
  saveMemory,
  updateMemory,
} from "../api";
import { Moon, Plus, Shield, Sun, Trash2, Volume2, X } from "lucide-react";
import type { UserMemoryItem } from "../types";

interface SettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  theme: "light" | "dark";
  onChangeTheme: (t: "light" | "dark") => void;
  speechSpeed: number;
  onChangeSpeechSpeed: (rate: number) => void;
  autoSpeak: boolean;
  onToggleAutoSpeak: (v: boolean) => void;
  memoryConsent: boolean;
  onToggleMemoryConsent: (v: boolean) => void;
  onDataCleared: () => void;
}

export function SettingsDrawer({
  open,
  onClose,
  theme,
  onChangeTheme,
  speechSpeed,
  onChangeSpeechSpeed,
  autoSpeak,
  onToggleAutoSpeak,
  memoryConsent,
  onToggleMemoryConsent,
  onDataCleared,
}: SettingsDrawerProps) {
  const [memories, setMemories] = useState<UserMemoryItem[]>([]);
  const [newKey, setNewKey] = useState("");
  const [newVal, setNewVal] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const loadMemories = useCallback(async () => {
    try {
      const list = await fetchMemories();
      setMemories(list);
    } catch {
      // ignore if fresh session
    }
  }, []);

  useEffect(() => {
    if (open) {
      setMsg(null);
      loadMemories();
    }
  }, [open, loadMemories]);

  if (!open) return null;

  const handleAddMemory = async () => {
    if (!memoryConsent || !newKey.trim() || !newVal.trim()) return;
    setBusy(true);
    setMsg(null);
    try {
      await saveMemory({ key: newKey.trim(), value: newVal.trim(), consent: true });
      setNewKey("");
      setNewVal("");
      await loadMemories();
      setMsg("Saved locally.");
    } catch (err) {
      setMsg(err instanceof Error ? err.message : "Could not save memory.");
    } finally {
      setBusy(false);
    }
  };

  const handleEditMemory = async (item: UserMemoryItem) => {
    const next = window.prompt(`Edit "${item.key}":`, item.value);
    if (next === null || !next.trim()) return;
    try {
      await updateMemory(item.id, { value: next.trim() });
      await loadMemories();
    } catch {
      setMsg("Could not update memory.");
    }
  };

  const handleDeleteMemory = async (id: number) => {
    try {
      await deleteMemory(id);
      setMemories((prev) => prev.filter((m) => m.id !== id));
    } catch {
      setMsg("Could not delete memory.");
    }
  };

  const handleClearAll = async () => {
    if (!window.confirm("Permanently delete ALL your conversations, uploads, and saved memory from this device?")) {
      return;
    }
    setBusy(true);
    try {
      await deleteAllUserData();
      setMemories([]);
      onDataCleared();
      setMsg("All your local data has been deleted.");
    } catch {
      setMsg("Could not delete data.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Settings and Privacy"
      className="fixed inset-0 z-50 flex justify-end bg-[#0B1B2B]/45 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="nami-card-in flex h-full w-full max-w-md flex-col overflow-y-auto bg-[var(--surface)] p-6 text-[var(--ink-primary)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-5 flex items-center justify-between border-b border-[var(--border-subtle)] pb-4">
          <h2 className="text-xl font-bold">Settings & Privacy</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-[var(--surface-muted)] hover:opacity-85"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-6 text-sm">
          {/* Theme */}
          <section className="space-y-2">
            <h3 className="font-semibold">Appearance</h3>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => onChangeTheme("light")}
                className={`flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-2xl border-2 font-semibold ${
                  theme === "light"
                    ? "border-[var(--brand-blue)] bg-[var(--brand-blue-soft)] text-[var(--brand-blue-dark)]"
                    : "border-[var(--border-subtle)]"
                }`}
              >
                <Sun className="h-4 w-4" /> Light
              </button>
              <button
                type="button"
                onClick={() => onChangeTheme("dark")}
                className={`flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-2xl border-2 font-semibold ${
                  theme === "dark"
                    ? "border-[var(--brand-blue)] bg-[var(--brand-blue-soft)] text-[var(--ink-primary)]"
                    : "border-[var(--border-subtle)]"
                }`}
              >
                <Moon className="h-4 w-4" /> Dark
              </button>
            </div>
          </section>

          {/* Voice Playback */}
          <section className="space-y-3">
            <div className="flex items-center gap-2 font-semibold">
              <Volume2 className="h-4 w-4 text-[var(--brand-blue)]" />
              <span>Voice Playback</span>
            </div>
            <label className="flex cursor-pointer items-center justify-between rounded-2xl border border-[var(--border-subtle)] px-4 py-3">
              <span>Read answers aloud automatically</span>
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => onToggleAutoSpeak(e.target.checked)}
                className="h-5 w-5 accent-[#1B6CA8]"
              />
            </label>
            <div className="grid grid-cols-3 gap-2">
              {[
                { label: "0.8× Slow", val: 0.8 },
                { label: "1.0× Normal", val: 1.0 },
                { label: "1.25× Fast", val: 1.25 },
              ].map((opt) => (
                <button
                  key={opt.val}
                  type="button"
                  onClick={() => onChangeSpeechSpeed(opt.val)}
                  className={`min-h-[40px] cursor-pointer rounded-xl border text-xs font-semibold ${
                    speechSpeed === opt.val
                      ? "border-[var(--brand-blue)] bg-[var(--brand-blue-soft)] text-[var(--brand-blue)]"
                      : "border-[var(--border-subtle)]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </section>

          {/* Controlled Memory */}
          <section className="space-y-3">
            <div className="flex items-center gap-2 font-semibold">
              <Shield className="h-4 w-4 text-[var(--civic-green)]" />
              <span>Personal Memory (Local Only)</span>
            </div>
            <label className="flex cursor-pointer items-center justify-between rounded-2xl border border-[var(--border-subtle)] px-4 py-3">
              <span>Allow saving preferences with consent</span>
              <input
                type="checkbox"
                checked={memoryConsent}
                onChange={(e) => onToggleMemoryConsent(e.target.checked)}
                className="h-5 w-5 accent-[#1E7D5A]"
              />
            </label>

            {memoryConsent && (
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] p-3">
                <div className="flex gap-2">
                  <input
                    value={newKey}
                    onChange={(e) => setNewKey(e.target.value)}
                    placeholder="Label (e.g. Name)"
                    className="w-1/3 rounded-xl border border-[var(--border-subtle)] bg-transparent px-3 py-2 text-xs"
                  />
                  <input
                    value={newVal}
                    onChange={(e) => setNewVal(e.target.value)}
                    placeholder="Value"
                    className="flex-1 rounded-xl border border-[var(--border-subtle)] bg-transparent px-3 py-2 text-xs"
                  />
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleAddMemory}
                    aria-label="Save memory item"
                    className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-xl bg-[var(--civic-green)] text-white"
                  >
                    <Plus className="h-4 w-4" />
                  </button>
                </div>

                {memories.length === 0 ? (
                  <p className="text-xs text-[var(--ink-secondary)]">No saved items yet.</p>
                ) : (
                  <ul className="space-y-1.5">
                    {memories.map((m) => (
                      <li
                        key={m.id}
                        className="flex items-center justify-between gap-2 rounded-xl bg-[var(--surface-muted)] px-3 py-2 text-xs"
                      >
                        <button
                          type="button"
                          onClick={() => handleEditMemory(m)}
                          className="cursor-pointer truncate text-left hover:underline"
                          title="Click to edit"
                        >
                          <span className="font-semibold">{m.key}:</span> {m.value}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteMemory(m.id)}
                          aria-label={`Delete ${m.key}`}
                          className="cursor-pointer text-[var(--warn-amber)] hover:opacity-80"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </section>

          {/* Privacy Guarantee + Delete All */}
          <section className="space-y-3 border-t border-[var(--border-subtle)] pt-4">
            <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              NAMI runs 100% locally on this device. No audio, text, or uploaded files are sent to paid or cloud AI services.
            </p>
            <button
              type="button"
              disabled={busy}
              onClick={handleClearAll}
              className="inline-flex min-h-[44px] w-full cursor-pointer items-center justify-center gap-2 rounded-2xl border border-red-300 bg-red-50 px-4 text-xs font-semibold text-red-700 hover:bg-red-100"
            >
              <Trash2 className="h-4 w-4" /> Delete all my data from this device
            </button>
            {msg && <p className="text-center text-xs font-medium text-[var(--civic-green)]">{msg}</p>}
          </section>
        </div>
      </div>
    </div>
  );
}
