"""Office & text-markup parser: DOCX, DOC, TXT, MD, HTML, XML, RTF, ODT."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

from .document_models import DocumentElement
from .file_detector import DetectedFileInfo
from .parser_registry import ParsedDocumentResult

# XXE-safe XML parser (disables external entity resolution & network access)
_SAFE_XML_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)


class _SafeHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "br"):
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            txt = data.strip()
            if txt:
                self.chunks.append(txt + " ")


def _strip_rtf(raw: str) -> str:
    text = re.sub(r"\\par[d]?", "\n", raw)
    text = re.sub(r"\{\*?\\[^{}]+\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = re.sub(r"[{}]", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class OfficeDocumentParser:
    name = "office_parser"
    supported_formats = {"docx", "doc", "txt", "rtf", "odt", "md", "html", "xml"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"extension": file_path.suffix.lower().lstrip(".")}

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        fmt = file_info.detected_format
        elements: list[DocumentElement] = []
        warnings: list[str] = []
        seq = 0

        try:
            if fmt == "docx":
                doc = DocxDocument(str(file_path))
                for child in doc.element.body.iterchildren():
                    if isinstance(child, CT_P):
                        para = Paragraph(child, doc)
                        txt = para.text.strip()
                        if not txt:
                            continue
                        style = (para.style.name or "").lower() if para.style else ""
                        el_type = "HEADING" if ("heading" in style or "title" in style) else "TEXT"
                        seq += 1
                        elements.append(
                            DocumentElement(
                                element_id=f"{document_id}#e{seq}",
                                element_type=el_type,
                                content=txt,
                                source_document_id=document_id,
                                extraction_method="python-docx",
                                extraction_confidence=0.98,
                            )
                        )
                    elif isinstance(child, CT_Tbl):
                        table = Table(child, doc)
                        rows = []
                        for row in table.rows:
                            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                            if any(cells):
                                rows.append(" | ".join(cells))
                        if rows:
                            seq += 1
                            elements.append(
                                DocumentElement(
                                    element_id=f"{document_id}#e{seq}",
                                    element_type="TABLE",
                                    content="\n".join(rows),
                                    source_document_id=document_id,
                                    extraction_method="python-docx",
                                    extraction_confidence=0.96,
                                )
                            )

            elif fmt == "odt":
                with zipfile.ZipFile(file_path, "r") as zf:
                    if "content.xml" not in zf.namelist():
                        raise ValueError("Invalid ODT: missing content.xml")
                    xml_bytes = zf.read("content.xml")
                root = etree.fromstring(xml_bytes, parser=_SAFE_XML_PARSER)
                text = " ".join(t.strip() for t in root.itertext() if t and t.strip())
                if text:
                    seq += 1
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#e{seq}",
                            element_type="TEXT",
                            content=text,
                            source_document_id=document_id,
                            extraction_method="odt_xml",
                            extraction_confidence=0.92,
                        )
                    )

            elif fmt == "doc":
                if not shutil.which("libreoffice"):
                    return ParsedDocumentResult(
                        parser_name=self.name,
                        extraction_method="libreoffice",
                        processing_status="EXTRACTION_FAILED",
                        warnings=["Legacy .doc conversion requires LibreOffice (not found)."],
                    )
                with tempfile.TemporaryDirectory(prefix="nami_doc_") as tmp_dir:
                    subprocess.run(
                        ["libreoffice", "--headless", "--convert-to", "txt:Text", "--outdir", tmp_dir, str(file_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=30,
                    )
                    out_txt = Path(tmp_dir) / f"{file_path.stem}.txt"
                    txt = out_txt.read_text(encoding="utf-8", errors="replace").strip() if out_txt.exists() else ""
                if txt:
                    seq += 1
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#e{seq}",
                            element_type="TEXT",
                            content=txt,
                            source_document_id=document_id,
                            extraction_method="libreoffice_headless",
                            extraction_confidence=0.9,
                        )
                    )

            elif fmt == "html":
                raw = file_path.read_text(encoding="utf-8", errors="replace")
                parser = _SafeHTMLTextExtractor()
                parser.feed(raw)
                txt = re.sub(r"\n{3,}", "\n\n", "".join(parser.chunks)).strip()
                if txt:
                    seq += 1
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#e{seq}",
                            element_type="TEXT",
                            content=txt,
                            source_document_id=document_id,
                            extraction_method="html_parser",
                            extraction_confidence=0.95,
                        )
                    )

            elif fmt == "xml":
                raw_bytes = file_path.read_bytes()
                root = etree.fromstring(raw_bytes, parser=_SAFE_XML_PARSER)
                txt = "\n".join(t.strip() for t in root.itertext() if t and t.strip())
                if txt:
                    seq += 1
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#e{seq}",
                            element_type="TEXT",
                            content=txt,
                            source_document_id=document_id,
                            extraction_method="lxml_xxe_safe",
                            extraction_confidence=0.95,
                        )
                    )

            elif fmt == "rtf":
                raw = file_path.read_text(encoding="utf-8", errors="replace")
                txt = _strip_rtf(raw)
                if txt:
                    seq += 1
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}#e{seq}",
                            element_type="TEXT",
                            content=txt,
                            source_document_id=document_id,
                            extraction_method="rtf_stripper",
                            extraction_confidence=0.88,
                        )
                    )

            else:  # txt, md
                raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    for block in re.split(r"\n\s*\n", raw):
                        b = block.strip()
                        if not b:
                            continue
                        el_type = "HEADING" if b.startswith("#") else "TEXT"
                        seq += 1
                        elements.append(
                            DocumentElement(
                                element_id=f"{document_id}#e{seq}",
                                element_type=el_type,
                                content=b,
                                source_document_id=document_id,
                                extraction_method="utf8_text",
                                extraction_confidence=1.0,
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
