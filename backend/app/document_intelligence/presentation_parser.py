"""Presentation parser: PPTX (OOXML XXE-safe: slides, titles, tables, notes) & legacy PPT."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree

from .document_models import DocumentElement
from .file_detector import DetectedFileInfo
from .parser_registry import ParsedDocumentResult

_SAFE_XML = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)


def _slide_sort_key(name: str) -> int:
    m = re.search(r"(\d+)\.xml$", name)
    return int(m.group(1)) if m else 0


class PresentationParser:
    name = "presentation_parser"
    supported_formats = {"pptx", "ppt"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"format": file_path.suffix.lower().lstrip(".")}

    def _parse_pptx(self, file_path: Path, document_id: str) -> ParsedDocumentResult:
        elements: list[DocumentElement] = []
        warnings: list[str] = []

        with zipfile.ZipFile(file_path, "r") as zf:
            names = set(zf.namelist())
            slide_paths = sorted(
                (n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                key=_slide_sort_key,
            )

            for s_num, s_path in enumerate(slide_paths, start=1):
                root = etree.fromstring(zf.read(s_path), parser=_SAFE_XML)
                texts = [t.text.strip() for t in root.findall(".//{*}t") if t.text and t.text.strip()]

                # Tables inside slide
                table_lines: list[str] = []
                for tbl in root.findall(".//{*}tbl"):
                    for tr in tbl.findall(".//{*}tr"):
                        row_cells = [
                            " ".join(t.text.strip() for t in tc.findall(".//{*}t") if t.text and t.text.strip())
                            for tc in tr.findall(".//{*}tc")
                        ]
                        if any(row_cells):
                            table_lines.append(" | ".join(row_cells))

                # Speaker notes if matching notesSlide exists
                notes_path = f"ppt/notesSlides/notesSlide{s_num}.xml"
                notes_texts: list[str] = []
                if notes_path in names:
                    n_root = etree.fromstring(zf.read(notes_path), parser=_SAFE_XML)
                    notes_texts = [
                        t.text.strip()
                        for t in n_root.findall(".//{*}t")
                        if t.text and t.text.strip() and not t.text.strip().isdigit()
                    ]

                parts = [f"Slide {s_num}"]
                if texts:
                    parts.append("\n".join(texts))
                if table_lines:
                    parts.append("Tables:\n" + "\n".join(table_lines))
                if notes_texts:
                    parts.append("Speaker Notes:\n" + " ".join(notes_texts))

                if len(parts) > 1:
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}:s{s_num}",
                            element_type="SLIDE",
                            content="\n".join(parts),
                            slide_number=s_num,
                            source_document_id=document_id,
                            extraction_method="pptx_ooxml_xml",
                            extraction_confidence=0.96,
                        )
                    )
                else:
                    warnings.append(f"Slide {s_num} contained no extractable text.")

            media_files = [n for n in names if n.startswith("ppt/media/")]
            if media_files:
                warnings.append(f"Presentation contains {len(media_files)} embedded media file(s).")

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method="pptx_ooxml_xml",
            processing_status="NATIVE_TEXT_EXTRACTED" if elements else "EMPTY_PAGE",
            elements=elements,
            slide_count=len(slide_paths),
            warnings=warnings,
        )

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        try:
            if file_info.detected_format == "pptx":
                return self._parse_pptx(file_path, document_id)
            if file_info.detected_format == "ppt":
                if not shutil.which("libreoffice"):
                    return ParsedDocumentResult(
                        parser_name=self.name,
                        extraction_method="libreoffice",
                        processing_status="EXTRACTION_FAILED",
                        warnings=["Legacy .ppt conversion requires LibreOffice (not found)."],
                    )
                with tempfile.TemporaryDirectory(prefix="nami_ppt_") as tmp_dir:
                    subprocess.run(
                        ["libreoffice", "--headless", "--convert-to", "pptx", "--outdir", tmp_dir, str(file_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=30,
                    )
                    pptx_path = Path(tmp_dir) / f"{file_path.stem}.pptx"
                    if pptx_path.exists():
                        return self._parse_pptx(pptx_path, document_id)
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method=file_info.detected_format,
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Presentation extraction failed: {exc}"],
            )
        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method=file_info.detected_format,
            processing_status="EXTRACTION_FAILED",
            warnings=["Could not extract presentation."],
        )
