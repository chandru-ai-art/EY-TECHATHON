"""Source-code parser: analyzes code statically as text (NEVER executes uploaded code)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .document_models import DocumentElement
from .file_detector import DetectedFileInfo, SOURCE_CODE_FORMATS
from .parser_registry import ParsedDocumentResult

_SYMBOL_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class|function|interface|type|export\s+(?:default\s+)?(?:function|class|const)|public|private|CREATE\s+TABLE)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)


class SourceCodeParser:
    name = "source_code_parser"
    supported_formats = set(SOURCE_CODE_FORMATS)

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"language": file_path.suffix.lower().lstrip(".")}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="static_text",
                processing_status="EMPTY_PAGE",
            )

        lines = raw.splitlines()
        symbols = list(dict.fromkeys(_SYMBOL_RE.findall(raw)))[:40]
        meta_content = (
            f"Source file: {file_info.filename} (.{file_info.detected_format}) | "
            f"Lines: {len(lines)} | Symbols: {', '.join(symbols) if symbols else 'None detected'}"
        )

        elements = [
            DocumentElement(
                element_id=f"{document_id}#code_meta",
                element_type="METADATA",
                content=meta_content,
                source_document_id=document_id,
                extraction_method="static_code_analysis",
                extraction_confidence=1.0,
            ),
            DocumentElement(
                element_id=f"{document_id}#code_body",
                element_type="CODE",
                content=raw[:60000],
                source_document_id=document_id,
                extraction_method="static_code_analysis",
                extraction_confidence=1.0,
            ),
        ]
        warnings = []
        if len(raw) > 60000:
            warnings.append("Source file truncated at 60,000 characters.")

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method="static_code_analysis",
            processing_status="NATIVE_TEXT_EXTRACTED",
            elements=elements,
            warnings=warnings,
        )
