"""Audio & Video parser: delegates to existing speech/stt.py when configured; never fakes support."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ..speech.stt import get_stt_status, transcribe_audio_bytes
from .document_models import DocumentElement
from .file_detector import AUDIO_FORMATS, VIDEO_FORMATS, DetectedFileInfo
from .parser_registry import ParsedDocumentResult


class MediaParser:
    name = "media_parser"
    supported_formats = set(AUDIO_FORMATS | VIDEO_FORMATS)

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"format": file_path.suffix.lower().lstrip("."), "stt_backend": get_stt_status()}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        fmt = file_info.detected_format
        if fmt in VIDEO_FORMATS and not shutil.which("ffmpeg"):
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="media-unavailable",
                processing_status="EXTRACTION_FAILED",
                warnings=[
                    f"Video extraction for '.{fmt}' requires ffmpeg (not installed in this runtime)."
                ],
            )

        try:
            audio_bytes = file_path.read_bytes()
            stt_res = transcribe_audio_bytes(audio_bytes, filename=file_info.filename, language="auto")
            txt = (stt_res.get("text") or "").strip()
            if not txt:
                return ParsedDocumentResult(
                    parser_name=self.name,
                    extraction_method=str(stt_res.get("provider", "stt")),
                    processing_status="EMPTY_PAGE",
                    warnings=["Audio transcription produced empty text."],
                )
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method=str(stt_res.get("provider", "stt")),
                processing_status="OCR_TEXT_EXTRACTED",
                elements=[
                    DocumentElement(
                        element_id=f"{document_id}#tr1",
                        element_type="TRANSCRIPT",
                        content=txt,
                        source_document_id=document_id,
                        extraction_method=str(stt_res.get("provider", "stt")),
                        extraction_confidence=0.85,
                    )
                ],
            )
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="stt-unavailable",
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Media transcription unavailable: {exc}"],
            )
