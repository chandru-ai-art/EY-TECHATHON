# NAMI Universal Document Intelligence (Mode A) — Developer Guide

NAMI operates in two strictly separated modes:
- **Mode A — Document Assistant**: User-owned multi-format document workspaces (`PDF`, `DOCX`, `PPTX`, `XLSX`, `CSV`, `Images`, `JSON`, `YAML`, `HTML`, `XML`, `MD`, `TXT`, `Source Code`, safe `ZIP`).
- **Mode B — Citizen Service Navigator**: Organizer-approved information pack + dual-layer grounding + deterministic Citizen Journey Engine.

> **Authority Boundary**: Mode A workspaces use isolated per-workspace vector stores (`data/vector_store/workspace_<id>/`) and SQLite tables (`document_workspaces`, `workspace_documents`, `document_elements`, `document_chat_sessions`, `document_processing_errors`). They **never** feed into Mode B's `approved_pack` layer.

---

## Supported Formats & Parsers

| Category | Formats | Parser Module | Notes |
|---|---|---|---|
| PDF | `.pdf` | `pdf_parser.py` | Page-by-page native `pypdf` extraction + per-page `pdftoppm` + `ocr_engine` fallback for scanned/outlined PDFs (up to 60 pages). Detects encrypted PDFs. |
| Office & Markup | `.docx`, `.doc`, `.txt`, `.md`, `.rtf`, `.odt`, `.html`, `.xml` | `office_parser.py` | `DOCX` preserves inline paragraph + table order; `XML`/`ODT` use `lxml` with `resolve_entities=False, no_network=True` (XXE-safe); `.doc` uses LibreOffice headless when installed. |
| Presentations | `.pptx`, `.ppt` | `presentation_parser.py` | Extracts slide numbers, slide text, tables, and speaker notes from OOXML. |
| Spreadsheets | `.xlsx`, `.xls`, `.csv`, `.ods` | `spreadsheet_parser.py` | Preserves sheet names, cell coordinates, calculated values, and formula strings separately without executing formulas. Flags suspicious formula-injection strings. |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.tiff`, `.bmp` | `image_parser.py` | 25 MP decompression-bomb cap; extracts text/tables/math via `ocr_engine` (`pytesseract` or Gemini Vision). |
| Structured Data | `.json`, `.jsonl`, `.yaml`, `.yml` | `structured_data_parser.py` | Safe parsing (`yaml.safe_load` only) with key/record metadata. |
| Source Code | `.py`, `.js`, `.ts`, `.jsx`, `.tsx`, `.java`, `.c`, `.cpp`, `.h`, `.sql`, `.sh`, `.css`, `.scss` | `source_code_parser.py` | Static text + symbol extraction only. Uploaded code is **never** executed. |
| Archives | `.zip` | `archive_parser.py` | Rejects ZIP bombs (`>40x` ratio, `>25 MB` uncompressed, `>25` entries), path traversal, nested ZIPs, and executables. |
| Audio / Video | `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.webm` | `media_parser.py` | Uses `speech/stt.py` when Whisper/OpenAI is configured; video requires `ffmpeg`. Discloses cleanly when unavailable. |

---

## Adding a New Parser

1. Create `backend/app/document_intelligence/my_parser.py` implementing `DocumentParser` (`supports`, `validate`, `get_metadata`, `extract` returning `ParsedDocumentResult`).
2. Add the extension + magic-byte signature rule in `file_detector.py`.
3. Register `reg.register(MyParser())` inside `create_default_parser_registry()` in `backend/app/document_intelligence/__init__.py`.

---

## Running Tests

```bash
EMBEDDING_PROVIDER=local LLM_PROVIDER=local_extractive backend/.venv/bin/python -m unittest discover -s backend/tests -v
cd frontend && npx tsc --noEmit && npm run build
```
