import { useCallback, useEffect, useRef, useState } from "react";
import { synthesizeSpeechAudio } from "../api";

/**
 * Plays 100% local speech audio from `/api/tts` (Piper ONNX / espeak-ng),
 * supporting pause, resume, stop, and speed control.
 * Falls back cleanly to local device speechSynthesis only if no local voice
 * model is installed; never reports cloud speech as local Piper.
 */
export function useAudioPlayer() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [ttsProvider, setTtsProvider] = useState<string>("");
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
    setIsPaused(false);
  }, []);

  const pause = useCallback(() => {
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
      setIsPaused(true);
    } else if ("speechSynthesis" in window && window.speechSynthesis.speaking) {
      window.speechSynthesis.pause();
      setIsPaused(true);
    }
  }, []);

  const resume = useCallback(() => {
    if (audioRef.current && audioRef.current.paused) {
      audioRef.current.play().catch(() => undefined);
      setIsPaused(false);
    } else if ("speechSynthesis" in window && window.speechSynthesis.paused) {
      window.speechSynthesis.resume();
      setIsPaused(false);
    }
  }, []);

  const speakLocalFallback = useCallback((text: string, locale: string, slow: boolean, rate: number) => {
    if (!("speechSynthesis" in window)) {
      setIsSpeaking(false);
      return;
    }
    window.speechSynthesis.cancel();
    const cleaned = text.replace(/https?:\/\/\S+/g, "").replace(/[*_`#]/g, "");
    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.lang = locale;
    utter.rate = slow ? Math.min(0.85, rate) : rate;

    const voices = window.speechSynthesis.getVoices();
    const localVoices = voices.filter((v) => v.localService);
    const pool = localVoices.length > 0 ? localVoices : [];
    const match =
      pool.find((v) => v.lang.toLowerCase() === locale.toLowerCase()) ||
      pool.find((v) => v.lang.toLowerCase().startsWith(locale.slice(0, 2).toLowerCase()));
    if (!match) {
      // Do not silently use unverified remote/cloud browser voices
      setTtsProvider("tts-unavailable");
      setIsSpeaking(false);
      return;
    }
    utter.voice = match;
    setTtsProvider("device-local-tts");
    utter.onend = () => {
      setIsSpeaking(false);
      setIsPaused(false);
    };
    utter.onerror = () => {
      setIsSpeaking(false);
      setIsPaused(false);
    };
    setIsSpeaking(true);
    setIsPaused(false);
    window.speechSynthesis.speak(utter);
  }, []);

  const speak = useCallback(
    async (text: string, language: string, locale: string, slow = false, rate = 1.0) => {
      stop();
      const myReq = requestIdRef.current;
      setIsSpeaking(true);
      setIsPaused(false);

      try {
        const { blob, provider } = await synthesizeSpeechAudio(text, language, slow);
        if (myReq !== requestIdRef.current) return;

        setTtsProvider(provider);
        const url = URL.createObjectURL(blob);
        objectUrlRef.current = url;
        const audio = new Audio(url);
        audio.playbackRate = Math.max(0.6, Math.min(1.8, rate));
        audioRef.current = audio;

        audio.onended = () => {
          if (myReq === requestIdRef.current) {
            setIsSpeaking(false);
            setIsPaused(false);
          }
          if (objectUrlRef.current === url) {
            URL.revokeObjectURL(url);
            objectUrlRef.current = null;
          }
        };
        audio.onerror = () => {
          if (myReq === requestIdRef.current) {
            speakLocalFallback(text, locale, slow, rate);
          }
        };
        await audio.play();
      } catch {
        if (myReq === requestIdRef.current) {
          speakLocalFallback(text, locale, slow, rate);
        }
      }
    },
    [stop, speakLocalFallback]
  );

  useEffect(() => stop, [stop]);

  return { isSpeaking, isPaused, ttsProvider, speak, pause, resume, stop };
}
