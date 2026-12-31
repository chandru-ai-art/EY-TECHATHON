# Genuine-Audio ASR Evaluation Guide

Real-world Word Error Rate (WER), Character Error Rate (CER), language ID, and
code-switching accuracy MUST be measured on genuine human recordings (not
synthetic TTS audio).

## Folder Structure
```text
backend/tests/eval_data/
├── asr_manifest.template.jsonl   # Example schema (copy to asr_manifest.jsonl)
├── asr_manifest.jsonl            # Your real evaluation manifest
└── clips/
    ├── en_01.wav
    ├── ta_01.wav
    ├── tanglish_01.wav
    ├── hi_01.wav
    ├── ml_01.wav
    ├── te_01.wav
    └── kn_01.wav
```

## Recording Guidelines
- Preferred format: 16 kHz mono 16-bit PCM WAV (`.webm`, `.ogg`, `.m4a`, `.mp3` also supported via PyAV/FFmpeg).
- Include 5–20 short utterances (3–12 s) per target language (`en`, `ta`, `tanglish`, `hi`, `ml`, `te`, `kn`).
- Include at least a few mild background-noise clips to test VAD robustness.
- Write exact human reference transcripts (matching spoken words and script).

## Run Benchmark
```bash
# Baseline (faster-whisper base INT8)
WHISPER_MODEL=base backend/.venv/bin/python backend/tests/eval_asr.py \
  --manifest backend/tests/eval_data/asr_manifest.jsonl

# Optional (only when >=2.5 GiB RAM free)
WHISPER_MODEL=small backend/.venv/bin/python backend/tests/eval_asr.py \
  --manifest backend/tests/eval_data/asr_manifest.jsonl
```
