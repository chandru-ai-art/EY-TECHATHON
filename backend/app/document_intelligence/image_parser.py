"""Image parser: PNG, JPG, JPEG, WEBP, TIFF, BMP with decompression-bomb guard & OCR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .document_models import DocumentElement
from .file_detector import DetectedFileInfo
from .ocr_engine import ocr_image_file
from .parser_registry import ParsedDocumentResult

# Guard against decompression bombs (~25 MP max)
Image.MAX_IMAGE_PIXELS = 25_000_000


class ImageParser:
    name = "image_parser"
    supported_formats = {"png", "jpg", "jpeg", "webp", "tiff", "bmp"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        try:
            with Image.open(file_path) as img:
                img.verify()
            return True, None
        except Image.DecompressionBombError:
            return False, "Image exceeds safe pixel decompression limit (25 MP)."
        except Exception as exc:
            return False, f"Invalid or corrupted image: {exc}"

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        with Image.open(file_path) as img:
            return {"width": img.width, "height": img.height, "mode": img.mode}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        try:
            with Image.open(file_path) as img:
                dims = f"{img.width}x{img.height} {img.mode}"
        except Image.DecompressionBombError:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="pillow",
                processing_status="EXTRACTION_FAILED",
                warnings=["Image exceeds 25 MP decompression safety limit."],
            )
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="pillow",
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Image open failed: {exc}"],
            )

        text, method, conf, warnings = ocr_image_file(
            file_path, prompt_hint=f"Uploaded image '{file_info.filename}' ({dims})"
        )
        if not text:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method=method,
                processing_status="EMPTY_PAGE",
                page_count=1,
                warnings=warnings or ["No readable text extracted from image."],
            )

        el = DocumentElement(
            element_id=f"{document_id}#img1",
            element_type="IMAGE",
            content=text,
            page_number=1,
            source_document_id=document_id,
            extraction_method=method,
            extraction_confidence=conf,
            warnings=warnings,
        )
        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method=method,
            processing_status="OCR_TEXT_EXTRACTED",
            elements=[el],
            page_count=1,
            warnings=warnings,
        )
