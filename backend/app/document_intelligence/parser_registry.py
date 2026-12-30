"""Extensible Parser Registry for Universal Document Intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .document_models import DocumentElement, ExtractionStatus
from .file_detector import DetectedFileInfo


@dataclass
class ParsedDocumentResult:
    parser_name: str
    extraction_method: str
    processing_status: ExtractionStatus
    elements: list[DocumentElement] = field(default_factory=list)
    page_count: int | None = None
    slide_count: int | None = None
    sheet_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class DocumentParser(Protocol):
    name: str
    supported_formats: set[str]

    def supports(self, file_info: DetectedFileInfo) -> bool: ...
    def validate(self, file_path: Path) -> tuple[bool, str | None]: ...
    def get_metadata(self, file_path: Path) -> dict[str, Any]: ...
    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult: ...


class ParserRegistry:
    """Central registry mapping file formats to modular parser implementations."""

    def __init__(self) -> None:
        self._parsers: list[DocumentParser] = []

    def register(self, parser: DocumentParser) -> None:
        self._parsers.append(parser)

    def get_parser(self, file_info: DetectedFileInfo) -> DocumentParser | None:
        for parser in self._parsers:
            if parser.supports(file_info):
                return parser
        return None

    def supported_formats(self) -> list[str]:
        formats: set[str] = set()
        for p in self._parsers:
            formats |= p.supported_formats
        return sorted(formats)
