import { useCallback, useEffect, useRef, useState } from "react";
import { transcribeAudio, type TranscribeResult } from "../api";

interface UseVoiceRecorderOptions {
  locale: string;
  languageCode: string;
  autoLanguage?: boolean;
  onFinalTranscript: (text: string, meta?: TranscribeResult) => void;
  onError: (message: string) => void;
}

const MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/mp4",
  "audio/ogg;codecs=opus",
  "audio/ogg",
];

function pickSupportedMimeType(): { mimeType: string; ext: string } {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return { mimeType: "", ext: "webm" };
  }
  for (const candidate of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(candidate)) {
      const ext = candidate.includes("mp4") ? "m4a" : candidate.includes("ogg") ? "ogg" : "webm";
      return { mimeType: candidate, ext };
    }
  }
  return { mimeType: "", ext: "webm" };
}

/**
 * 100% local voice capture hook (Chrome, Firefox, Safari/iOS compatible):
 * - Captures microphone audio locally via MediaRecorder (NO cloud Web Speech API!).
 * - Measures live RMS audio energy via Web Audio API for waveform visualization
 *   and hands-free auto-stop on silence.
 * - Supports cancel(), retry(), and optional editable transcript preview.
 * - Sends audio ONLY to the local backend `/api/stt` (faster-whisper + Silero VAD).
 */
export function useVoiceRecorder({
  languageCode,
  autoLanguage = false,
  onFinalTranscript,
  onError,
}: UseVoiceRecorderOptions) {
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [interimText, setInterimText] = useState("");
  const [audioLevel, setAudioLevel] = useState(0);
  const [lastRecordingAvailable, setLastRecordingAvailable] = useState(false);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const lastBlobRef = useRef<{ blob: Blob; ext: string } | null>(null);
  const cancelledRef = useRef(false);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const silenceStartRef = useRef<number | null>(null);
  const spokeRef = useRef(false);

  const cleanupAudioGraph = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    setAudioLevel(0);
  }, []);

  const stopTracks = (stream: MediaStream | null) => {
    stream?.getTracks().forEach((t) => t.stop());
  };

  const runTranscription = useCallback(
    async (blob: Blob, ext: string) => {
      setIsTranscribing(true);
      setInterimText("Transcribing locally…");
      try {
        const langHint = autoLanguage ? "auto" : languageCode;
        const result = await transcribeAudio(blob, langHint, `recording.${ext}`);
        setInterimText("");
        if (result.text.trim()) {
          onFinalTranscript(result.text.trim(), result);
        } else {
          onError("no-speech-detected");
        }
      } catch (err) {
        setInterimText("");
        onError(err instanceof Error ? err.message : "local-stt-unavailable");
      } finally {
        setIsTranscribing(false);
      }
    },
    [autoLanguage, languageCode, onFinalTranscript, onError]
  );

  const stop = useCallback(() => {
    cleanupAudioGraph();
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    setIsListening(false);
  }, [cleanupAudioGraph]);

  const cancel = useCallback(() => {
    cancelledRef.current = true;
    cleanupAudioGraph();
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    stopTracks(streamRef.current);
    streamRef.current = null;
    chunksRef.current = [];
    setInterimText("");
    setIsListening(false);
    setIsTranscribing(false);
  }, [cleanupAudioGraph]);

  const retryLast = useCallback(async () => {
    if (!lastBlobRef.current || isTranscribing) return;
    await runTranscription(lastBlobRef.current.blob, lastBlobRef.current.ext);
  }, [isTranscribing, runTranscription]);

  const start = useCallback(async () => {
    setInterimText("");
    cancelledRef.current = false;
    silenceStartRef.current = null;
    spokeRef.current = false;

    if (!navigator.mediaDevices?.getUserMedia) {
      onError("mic-unavailable");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      const { mimeType, ext } = pickSupportedMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);

      chunksRef.current = [];
      mediaRecorderRef.current = recorder;

      // Local Web Audio RMS meter + gentle hands-free silence endpointing
      try {
        const AudioCtxCtor =
          window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtxCtor();
        audioCtxRef.current = ctx;
        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        source.connect(analyser);
        const buf = new Uint8Array(analyser.frequencyBinCount);

        const tick = () => {
          if (!mediaRecorderRef.current || mediaRecorderRef.current.state !== "recording") {
            return;
          }
          analyser.getByteTimeDomainData(buf);
          let sumSq = 0;
          for (let i = 0; i < buf.length; i++) {
            const v = (buf[i] - 128) / 128;
            sumSq += v * v;
          }
          const rms = Math.sqrt(sumSq / buf.length);
          setAudioLevel(Math.min(1, rms * 5.2));

          const now = performance.now();
          if (rms > 0.032) {
            spokeRef.current = true;
            silenceStartRef.current = null;
          } else if (spokeRef.current) {
            if (silenceStartRef.current === null) {
              silenceStartRef.current = now;
            } else if (now - silenceStartRef.current > 1800) {
              stop();
              return;
            }
          }
          rafRef.current = requestAnimationFrame(tick);
        };
        rafRef.current = requestAnimationFrame(tick);
      } catch {
        // Level meter optional
      }

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        cleanupAudioGraph();
        stopTracks(stream);
        streamRef.current = null;
        setIsListening(false);

        if (cancelledRef.current) {
          chunksRef.current = [];
          return;
        }

        const blob = new Blob(chunksRef.current, { type: mimeType || "audio/webm" });
        if (blob.size < 450) {
          setInterimText("");
          return;
        }
        lastBlobRef.current = { blob, ext };
        setLastRecordingAvailable(true);
        await runTranscription(blob, ext);
      };

      recorder.start(250);
      setIsListening(true);
    } catch {
      cleanupAudioGraph();
      onError("microphone-permission-denied");
    }
  }, [onError, cleanupAudioGraph, stop, runTranscription]);

  useEffect(() => {
    return () => {
      cancelledRef.current = true;
      cleanupAudioGraph();
      stopTracks(streamRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
    };
  }, [cleanupAudioGraph]);

  return {
    isListening,
    isTranscribing,
    interimText,
    audioLevel,
    lastRecordingAvailable,
    start,
    stop,
    cancel,
    retryLast,
  };
}
