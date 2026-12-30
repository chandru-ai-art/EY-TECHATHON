"""Structured data parser: JSON, JSONL, YAML (safe_load only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .document_models import DocumentElement
from .file_detector import DetectedFileInfo
from .parser_registry import ParsedDocumentResult


def _summarize_structure(obj: Any) -> str:
    if isinstance(obj, dict):
        return f"Object keys ({len(obj)}): {', '.join(str(k) for k in list(obj.keys())[:25])}"
    if isinstance(obj, list):
        sample_keys = (
            ", ".join(str(k) for k in list(obj[0].keys())[:15])
            if obj and isinstance(obj[0], dict)
            else "scalar/mixed"
        )
        return f"Array ({len(obj)} items); first record keys: {sample_keys}"
    return f"Value type: {type(obj).__name__}"


class StructuredDataParser:
    name = "structured_data_parser"
    supported_formats = {"json", "jsonl", "yaml"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"format": file_path.suffix.lower().lstrip(".")}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        fmt = file_info.detected_format
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        elements: list[DocumentElement] = []
        warnings: list[str] = []

        try:
            if fmt == "json":
                parsed = json.loads(raw)
                meta_txt = _summarize_structure(parsed)
                pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#meta",
                        element_type="METADATA",
                        content=meta_txt,
                        source_document_id=document_id,
                        extraction_method="json_stdlib",
                    )
                )
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#body",
                        element_type="TEXT",
                        content=pretty[:50000],
                        source_document_id=document_id,
                        extraction_method="json_stdlib",
                    )
                )
            elif fmt == "jsonl":
                records = []
                for idx, line in enumerate(raw.splitlines(), start=1):
                    ln = line.strip()
                    if not ln:
                        continue
                    try:
                        records.append(json.loads(ln))
                    except json.JSONDecodeError as exc:
                        warnings.append(f"Line {idx}: invalid JSON ({exc})")
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#jsonl",
                        element_type="METADATA",
                        content=_summarize_structure(records),
                        source_document_id=document_id,
                        extraction_method="jsonl_stdlib",
                    )
                )
                if records:
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#records",
                            element_type="TEXT",
                            content=json.dumps(records[:300], ensure_ascii=False, indent=2)[:50000],
                            source_document_id=document_id,
                            extraction_method="jsonl_stdlib",
                        )
                    )
            else:  # yaml
                parsed = yaml.safe_load(raw)
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#yaml_meta",
                        element_type="METADATA",
                        content=_summarize_structure(parsed),
                        source_document_id=document_id,
                        extraction_method="pyyaml_safe_load",
                    )
                )
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#yaml_body",
                        element_type="TEXT",
                        content=yaml.safe_dump(parsed, allow_unicode=True, sort_keys=False)[:50000],
                        source_document_id=document_id,
                        extraction_method="pyyaml_safe_load",
                    )
                )
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method=fmt,
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Failed to parse .{fmt}: {exc}"],
            )

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method=elements[0].extraction_method if elements else fmt,
            processing_status="NATIVE_TEXT_EXTRACTED" if elements else "EMPTY_PAGE",
            elements=elements,
            warnings=warnings,
        )
