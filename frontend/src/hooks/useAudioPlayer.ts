import { useCallback, useEffect, useRef, useState } from "react";
import { synthesizeSpeechAudio } from "../api";

/**
 * Plays natural Indian voice audio from `/api/tts` (Bodhan AI / edge-tts),
 * gracefully falling back to browser `speechSynthesis` if offline.
 */
export function useAudioPlayer() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const requestIdRef = useRef(0);

  const stop = useCallback(() => {
    requestIdRef.current += 1;
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current = null;
    }
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  }, []);

  const speakBrowserFallback = useCallback((text: string, locale: string, slow: boolean) => {
    if (!("speechSynthesis" in window)) {
      setIsSpeaking(false);
      return;
    }
    window.speechSynthesis.cancel();
    const cleaned = text.replace(/https?:\/\/\S+/g, "").replace(/[*_`#]/g, "");
    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.lang = locale;
    utter.rate = slow ? 0.85 : 0.96;

    const voices = window.speechSynthesis.getVoices();
    const match =
      voices.find((v) => v.lang.toLowerCase() === locale.toLowerCase()) ||
      voices.find((v) => v.lang.toLowerCase().startsWith(locale.slice(0, 2).toLowerCase()));
    if (match) utter.voice = match;

    utter.onend = () => setIsSpeaking(false);
    utter.onerror = () => setIsSpeaking(false);
    setIsSpeaking(true);
    window.speechSynthesis.speak(utter);
  }, []);

  const speak = useCallback(
    async (text: string, language: string, locale: string, slow = false) => {
      stop();
      const myReq = requestIdRef.current;
      setIsSpeaking(true);

      try {
        const blob = await synthesizeSpeechAudio(text, language, slow);
        if (myReq !== requestIdRef.current) return;

        const url = URL.createObjectURL(blob);
        objectUrlRef.current = url;
        const audio = new Audio(url);
        audioRef.current = audio;

        audio.onended = () => {
          if (myReq === requestIdRef.current) {
            setIsSpeaking(false);
          }
          if (objectUrlRef.current === url) {
            URL.revokeObjectURL(url);
            objectUrlRef.current = null;
          }
        };
        audio.onerror = () => {
          if (myReq === requestIdRef.current) {
            speakBrowserFallback(text, locale, slow);
          }
        };
        await audio.play();
      } catch {
        if (myReq === requestIdRef.current) {
          speakBrowserFallback(text, locale, slow);
        }
      }
    },
    [stop, speakBrowserFallback]
  );

  useEffect(() => stop, [stop]);

  return { isSpeaking, speak, stop };
}
