"""Advanced PDF parser: native text + per-page pdftoppm OCR fallback + math/mixed support."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .document_models import DocumentElement, ExtractionStatus
from .file_detector import DetectedFileInfo
from .ocr_engine import ocr_image_file
from .parser_registry import ParsedDocumentResult

logger = logging.getLogger(__name__)

MAX_PDF_PAGES = 60
_MATH_CUE_RE = re.compile(r"(O\([^)]+\)|Θ\([^)]+\)|Ω\([^)]+\)|∑|∏|≤|≥|≠|∈|∀|∃|\bAlgorithm\b|\bProcedure\b)", re.I)


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _render_single_pdf_page(pdf_path: Path, page_num: int, out_dir: Path) -> Path | None:
    """Render a single PDF page to PNG using pdftoppm (bounded memory, single-page)."""
    if not shutil.which("pdftoppm"):
        return None
    prefix = out_dir / f"page_{page_num}"
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                "140",
                "-f",
                str(page_num),
                "-l",
                str(page_num),
                "-singlefile",
                str(pdf_path),
                str(prefix),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        png = Path(f"{prefix}.png")
        return png if png.exists() else None
    except Exception as exc:
        logger.warning("pdftoppm failed on page %d of %s: %s", page_num, pdf_path.name, exc)
        return None


class PDFParser:
    name = "pdf_parser"
    supported_formats = {"pdf"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format == "pdf"

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        try:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                return False, "PDF is password-protected / encrypted."
            if len(reader.pages) == 0:
                return False, "PDF contains 0 pages."
            if len(reader.pages) > MAX_PDF_PAGES:
                return False, f"PDF exceeds maximum allowed page limit ({MAX_PDF_PAGES} pages)."
            return True, None
        except Exception as exc:
            return False, f"Corrupted or unreadable PDF: {exc}"

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        reader = PdfReader(str(file_path))
        is_enc = bool(reader.is_encrypted)
        return {
            "page_count": None if is_enc else len(reader.pages),
            "is_encrypted": is_enc,
        }

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        try:
            reader = PdfReader(str(file_path))
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="pypdf",
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Failed to open PDF: {exc}"],
            )

        if reader.is_encrypted:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="pypdf",
                processing_status="ENCRYPTED_PDF",
                page_count=None,
                warnings=["Password-protected PDF cannot be read without decryption."],
            )

        total_pages = len(reader.pages)
        if total_pages > MAX_PDF_PAGES:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="pypdf",
                processing_status="UNSUPPORTED_PDF",
                page_count=total_pages,
                warnings=[f"PDF has {total_pages} pages, exceeding limit of {MAX_PDF_PAGES}."],
            )

        elements: list[DocumentElement] = []
        warnings: list[str] = []
        native_pages = 0
        ocr_pages = 0
        empty_pages = 0
        seq = 0

        with tempfile.TemporaryDirectory(prefix="nami_pdf_ocr_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for page_num, page in enumerate(reader.pages, start=1):
                native_text = _clean(page.extract_text() or "")
                if len(native_text) >= 25:
                    native_pages += 1
                    seq += 1
                    el_type = "EQUATION" if _MATH_CUE_RE.search(native_text) else "TEXT"
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}:p{page_num}#{seq}",
                            element_type=el_type,
                            content=native_text,
                            page_number=page_num,
                            source_document_id=document_id,
                            extraction_method="native_pypdf",
                            extraction_confidence=0.98,
                        )
                    )
                    continue

                # Page has little/no native text -> per-page OCR fallback
                png_path = _render_single_pdf_page(file_path, page_num, tmp_path)
                if png_path is not None:
                    ocr_text, method, conf, ocr_warns = ocr_image_file(
                        png_path,
                        prompt_hint=f"Page {page_num} of PDF '{file_info.filename}'",
                    )
                    ocr_text = _clean(ocr_text)
                    warnings.extend([f"Page {page_num}: {w}" for w in ocr_warns])
                    if ocr_text:
                        ocr_pages += 1
                        seq += 1
                        el_type = "EQUATION" if _MATH_CUE_RE.search(ocr_text) else "TEXT"
                        elements.append(
                            DocumentElement(
                                element_id=f"{document_id}:p{page_num}#{seq}",
                                element_type=el_type,
                                content=ocr_text,
                                page_number=page_num,
                                source_document_id=document_id,
                                extraction_method=method,
                                extraction_confidence=conf,
                                warnings=[f"Extracted via OCR ({method}); verify sensitive formulas/numbers."],
                            )
                        )
                        continue

                empty_pages += 1
                warnings.append(f"Page {page_num}: no readable native or OCR text extracted.")

        if native_pages > 0 and ocr_pages == 0 and empty_pages == 0:
            status: ExtractionStatus = "NATIVE_TEXT_EXTRACTED"
            method_summary = "native_pypdf"
        elif ocr_pages > 0 and native_pages == 0 and empty_pages == 0:
            status = "OCR_TEXT_EXTRACTED"
            method_summary = "ocr_fallback"
        elif native_pages + ocr_pages > 0:
            status = "PARTIALLY_EXTRACTED" if empty_pages > 0 else "OCR_TEXT_EXTRACTED"
            method_summary = "mixed_native_and_ocr"
        else:
            status = "EMPTY_PAGE" if total_pages > 0 else "EXTRACTION_FAILED"
            method_summary = "none"

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method=method_summary,
            processing_status=status,
            elements=elements,
            page_count=total_pages,
            warnings=warnings,
        )
