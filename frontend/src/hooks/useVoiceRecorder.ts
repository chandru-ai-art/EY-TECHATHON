import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudio } from "../api";

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  maxAlternatives: number;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

declare global {
  interface Window {
    SpeechRecognition?: new () => SpeechRecognitionLike;
    webkitSpeechRecognition?: new () => SpeechRecognitionLike;
  }
}

interface UseVoiceRecorderOptions {
  locale: string;
  languageCode: string;
  onFinalTranscript: (text: string) => void;
  onError: (message: string) => void;
}

/**
 * Dual-mode voice capture hook:
 * 1. Uses browser Web Speech API for instant real-time Indian-language transcription.
 * 2. Simultaneously records via MediaRecorder only when Web Speech isn't available,
 *    uploading audio to `/api/stt` (Whisper) automatically.
 */
export function useVoiceRecorder({
  locale,
  languageCode,
  onFinalTranscript,
  onError,
}: UseVoiceRecorderOptions) {
  const [isListening, setIsListening] = useState(false);
  const [interimText, setInterimText] = useState("");

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const finalTextRef = useRef("");
  const deliveredRef = useRef(false);

  const stopTracks = (stream: MediaStream | null) => {
    stream?.getTracks().forEach((t) => t.stop());
  };

  const stop = useCallback(() => {
    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // already stopped
      }
      recognitionRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsListening(false);
  }, []);

  const start = useCallback(async () => {
    setInterimText("");
    finalTextRef.current = "";
    deliveredRef.current = false;

    const SpeechCtor = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (SpeechCtor) {
      try {
        const rec = new SpeechCtor();
        rec.lang = locale;
        rec.interimResults = true;
        rec.continuous = false;
        rec.maxAlternatives = 1;

        rec.onresult = (event) => {
          let interim = "";
          let finalized = finalTextRef.current;
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const res = event.results[i];
            const piece = res[0]?.transcript || "";
            if (res.isFinal) {
              finalized = `${finalized} ${piece}`.trim();
            } else {
              interim += piece;
            }
          }
          finalTextRef.current = finalized;
          setInterimText(`${finalized} ${interim}`.trim());
        };

        rec.onerror = (ev) => {
          setIsListening(false);
          recognitionRef.current = null;
          if (ev.error !== "no-speech" && ev.error !== "aborted") {
            onError(ev.error === "not-allowed" ? "microphone-permission-denied" : ev.error);
          }
        };

        rec.onend = () => {
          setIsListening(false);
          recognitionRef.current = null;
          const text = finalTextRef.current.trim();
          if (text && !deliveredRef.current) {
            deliveredRef.current = true;
            setInterimText("");
            onFinalTranscript(text);
          }
        };

        recognitionRef.current = rec;
        rec.start();
        setIsListening(true);
        return;
      } catch {
        // Fall through to MediaRecorder -> backend Whisper
      }
    }

    // Fallback: record audio clip and send to backend Whisper STT
    if (!navigator.mediaDevices?.getUserMedia) {
      onError("mic-unavailable");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        stopTracks(stream);
        setIsListening(false);
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        if (blob.size < 400) return;
        try {
          const result = await transcribeAudio(blob, languageCode);
          if (result.text.trim()) {
            onFinalTranscript(result.text.trim());
          }
        } catch {
          onError("mic-unavailable");
        }
      };

      recorder.start();
      setIsListening(true);
    } catch {
      onError("microphone-permission-denied");
    }
  }, [locale, languageCode, onFinalTranscript, onError]);

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.abort();
      } catch {
        // noop
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  return { isListening, interimText, start, stop };
}
