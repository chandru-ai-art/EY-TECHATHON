"""Safe ZIP archive inspector with ZIP-bomb, path-traversal, and executable protections."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .document_models import DocumentElement
from .file_detector import BLOCKED_EXECUTABLE_EXTENSIONS, DetectedFileInfo, detect_file
from .parser_registry import ParsedDocumentResult, ParserRegistry

MAX_ARCHIVE_ENTRIES = 25
MAX_TOTAL_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
MAX_COMPRESSION_RATIO = 40.0


class SafeArchiveParser:
    name = "archive_parser"
    supported_formats = {"zip"}

    def __init__(self, registry: ParserRegistry) -> None:
        self._registry = registry

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format == "zip"

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ARCHIVE_ENTRIES:
                    return False, f"Archive exceeds max entry limit ({MAX_ARCHIVE_ENTRIES})."
                total_uncompressed = 0
                total_compressed = 0
                for info in infos:
                    if info.is_dir():
                        continue
                    # Path traversal guard
                    norm_parts = Path(info.filename).parts
                    if info.filename.startswith(("/", "\\")) or ".." in norm_parts:
                        return False, f"Unsafe archive path detected: {info.filename}"
                    ext = Path(info.filename).suffix.lower().lstrip(".")
                    if ext == "zip":
                        return False, "Nested archives are rejected for security."
                    if ext in BLOCKED_EXECUTABLE_EXTENSIONS:
                        return False, f"Archive contains blocked executable '{info.filename}'."
                    total_uncompressed += info.file_size
                    total_compressed += max(1, info.compress_size)
                    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
                        return False, "Archive uncompressed size exceeds 25 MB safety limit."
                    if info.file_size / max(1, info.compress_size) > MAX_COMPRESSION_RATIO:
                        return False, f"Suspicious ZIP compression ratio detected on '{info.filename}'."
                if total_uncompressed / max(1, total_compressed) > MAX_COMPRESSION_RATIO:
                    return False, "Suspicious archive overall compression ratio (ZIP bomb guard)."
            return True, None
        except zipfile.BadZipFile:
            return False, "Corrupted or invalid ZIP archive."
        except Exception as exc:
            return False, f"Archive validation failed: {exc}"

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        with zipfile.ZipFile(file_path, "r") as zf:
            return {"entries": len([i for i in zf.infolist() if not i.is_dir()])}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        ok, err = self.validate(file_path)
        if not ok:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="zip_guard",
                processing_status="EXTRACTION_FAILED",
                warnings=[err or "Archive rejected."],
            )

        elements: list[DocumentElement] = []
        warnings: list[str] = []

        with tempfile.TemporaryDirectory(prefix="nami_zip_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            with zipfile.ZipFile(file_path, "r") as zf:
                for idx, info in enumerate(zf.infolist(), start=1):
                    if info.is_dir():
                        continue
                    data = zf.read(info.filename)
                    inner_name = Path(info.filename).name
                    inner_det = detect_file(inner_name, data)
                    if not inner_det.is_supported or inner_det.detected_format == "zip":
                        warnings.append(f"Skipped '{info.filename}': {inner_det.rejection_reason or 'unsupported'}")
                        continue
                    parser = self._registry.get_parser(inner_det)
                    if parser is None:
                        warnings.append(f"No parser registered for '{info.filename}'.")
                        continue
                    inner_file = tmp_path / f"{idx}_{inner_name}"
                    inner_file.write_bytes(data)
                    res = parser.extract(inner_file, f"{document_id}:{inner_name}", inner_det)
                    warnings.extend(res.warnings)
                    for el in res.elements:
                        elements.append(
                            el.model_copy(
                                update={
                                    "content": f"[From {info.filename}]\n{el.content}",
                                    "source_document_id": document_id,
                                }
                            )
                        )

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method="controlled_zip_extraction",
            processing_status="NATIVE_TEXT_EXTRACTED" if elements else "EXTRACTION_FAILED",
            elements=elements,
            warnings=warnings,
        )
