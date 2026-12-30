"""Document ingestion and section/page-aware chunking for PDF, DOCX, TXT, and Markdown."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path

import httpx
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from ..config import settings

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"} | IMAGE_EXTENSIONS


@dataclass
class DocumentChunk:
    chunk_id: str
    document_name: str
    source_folder: str
    page: int | None
    section: str | None
    text: str
    document_id: str | None = None
    version: str | None = None
    source_layer: str = "citizen_upload"


def compute_file_hash(path: Path) -> str:
    """Return SHA-256 hex digest of a file for integrity and change tracking."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def get_document_page_count(path: Path) -> int | None:
    """Return accurate page count for PDFs (and 1 for images); None otherwise."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            return len(PdfReader(str(path)).pages)
        except Exception:
            return None
    if ext in IMAGE_EXTENSIONS:
        return 1
    return None


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf(path: Path) -> list[tuple[int | None, str | None, str]]:
    """Extract PDF pages with automatic per-page pdftoppm + OCR fallback for scanned/outlined PDFs."""
    from ..document_intelligence.file_detector import detect_file
    from ..document_intelligence.pdf_parser import PDFParser

    parser = PDFParser()
    det = detect_file(path.name, path.read_bytes())
    res = parser.extract(path, document_id=path.name, file_info=det)
    segments: list[tuple[int | None, str | None, str]] = []
    for el in res.elements:
        if el.content.strip():
            segments.append((el.page_number, f"Page {el.page_number or 1}", el.content.strip()))
    return segments


def _extract_docx(path: Path) -> list[tuple[int | None, str | None, str]]:
    """Extract DOCX paragraphs and tables in exact inline document order."""
    doc = DocxDocument(str(path))
    segments: list[tuple[int | None, str | None, str]] = []
    current_section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = _clean_text("\n".join(buffer))
        if text:
            segments.append((None, current_section, text))
        buffer.clear()

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "title" in style_name:
                flush()
                current_section = txt[:100]
                buffer.append(txt)
            else:
                buffer.append(txt)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                buffer.append("\n".join(rows))

    flush()
    return segments


def _extract_markdown_or_text(path: Path) -> list[tuple[int | None, str | None, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = _clean_text(raw)
    if not cleaned:
        return []

    segments: list[tuple[int | None, str | None, str]] = []
    current_section: str | None = None
    buffer: list[str] = []

    # Match Markdown headings (# / ## / ###) or numbered section headers in plain .txt files
    is_markdown = path.suffix.lower() == ".md"
    if is_markdown:
        heading_re = re.compile(r"^(#{1,3}\s+(.+))$")
    else:
        heading_re = re.compile(r"^(?:(#{1,3}\s+(.+))|(\d+\.\s+[A-Z][^\n.]{2,90}))$")

    def flush() -> None:
        text = _clean_text("\n".join(buffer))
        if text:
            segments.append((None, current_section, text))
        buffer.clear()

    for line in cleaned.split("\n"):
        stripped = line.strip()
        if is_markdown and stripped.startswith("# NAMI –"):
            continue
        m = heading_re.match(stripped)
        if m:
            heading_text = (m.group(2) or m.group(3) or "").strip()
            # Keep heading attached to its body rather than creating an orphan heading chunk
            if len("\n".join(buffer).strip()) > 30:
                flush()
            current_section = heading_text[:100]
            buffer.append(heading_text)
        else:
            buffer.append(stripped)

    flush()
    return segments


def _chunk_segment(
    text: str, chunk_size: int = 750, overlap: int = 120
) -> list[str]:
    """Split text into readable overlapping chunks preserving paragraph breaks."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            # Prefer breaking at a paragraph or sentence boundary
            for sep in ("\n\n", "\n", "। ", ". ", "? ", "! "):
                pos = text.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        # Snap overlap start forward to a clean word/line boundary
        if next_start < length and not text[next_start - 1].isspace():
            for sep in ("\n", " "):
                pos = text.find(sep, next_start, end)
                if pos != -1:
                    next_start = pos + 1
                    break
        start = next_start
    return chunks


def _extract_image(path: Path) -> list[tuple[int | None, str | None, str]]:
    """Extract text from an uploaded document image using Gemini Vision or pytesseract OCR."""
    if settings.gemini_api_key:
        mime_type, _ = mimetypes.guess_type(str(path))
        if not mime_type:
            mime_type = "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                "Transcribe ALL visible text from this document image accurately, "
                                "preserving the original language(s) (Tamil, Hindi, English, etc.). "
                                "Do not add commentary, assumptions, or extra explanation."
                            )
                        },
                        {"inline_data": {"mime_type": mime_type, "data": b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048},
        }
        candidates = [settings.gemini_model]
        for alt in ("gemini-3-flash-preview", "gemini-3.1-flash-lite"):
            if alt not in candidates:
                candidates.append(alt)

        resp = None
        last_status: int | str = "network"
        for model_name in candidates:
            model_endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            )
            try:
                resp = httpx.post(
                    model_endpoint,
                    headers={"x-goog-api-key": settings.gemini_api_key},
                    json=payload,
                    timeout=45.0,
                )
                resp.raise_for_status()
                break
            except httpx.HTTPError as exc:
                last_status = (
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "network"
                )
                resp = None
        if resp is None:
            raise RuntimeError(f"Image OCR service error ({last_status}).") from None
        parts = resp.json()["candidates"][0]["content"]["parts"]
        text = _clean_text("".join(p.get("text", "") for p in parts))
        if text:
            return [(1, "Image Document", text)]
        raise ValueError("No readable text found in the uploaded image.")

    try:
        from PIL import Image
        import pytesseract  # type: ignore

        text = _clean_text(pytesseract.image_to_string(Image.open(path)))
        if text:
            return [(1, "Image Document", text)]
        raise ValueError("No readable text found in the uploaded image.")
    except ImportError as exc:
        raise ValueError(
            "Image OCR requires GEMINI_API_KEY in .env (recommended) or tesseract/pytesseract installed. "
            "Please upload a PDF, DOCX, or TXT file, or configure GEMINI_API_KEY."
        ) from exc


def load_document_chunks(
    path: Path,
    source_folder: str = "knowledge_base",
    chunk_size: int = 750,
    overlap: int = 120,
    document_id: str | None = None,
    version: str | None = None,
    source_layer: str = "citizen_upload",
) -> list[DocumentChunk]:
    """Extract text from a supported document and return overlapping chunks with provenance."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        segments = _extract_pdf(path)
    elif ext == ".docx":
        segments = _extract_docx(path)
    elif ext in IMAGE_EXTENSIONS:
        segments = _extract_image(path)
    else:
        segments = _extract_markdown_or_text(path)

    doc_id = document_id or f"{source_folder}:{path.name}"
    doc_ver = version or "1.0"

    chunks: list[DocumentChunk] = []
    seq = 0
    for page, section, seg_text in segments:
        prefix = ""
        if section and not seg_text.startswith(section):
            prefix = f"{section}\n"
        for piece in _chunk_segment(prefix + seg_text, chunk_size=chunk_size, overlap=overlap):
            seq += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}:v{doc_ver}#{seq}",
                    document_name=path.name,
                    source_folder=source_folder,
                    page=page,
                    section=section,
                    text=piece,
                    document_id=doc_id,
                    version=doc_ver,
                    source_layer=source_layer,
                )
            )
    return chunks


def read_document_preview(path: Path, max_chars: int = 360) -> str:
    try:
        chunks = load_document_chunks(path, chunk_size=max_chars, overlap=0)
        if chunks:
            return chunks[0].text[:max_chars].strip()
    except Exception:
        pass
    return ""
