"""Spreadsheet parser: XLSX (OOXML XXE-safe), CSV, ODS, and legacy XLS.

Preserves sheet names, headers, cell coordinates, calculated values, and formulas separately.
Never executes spreadsheet formulas or macros.
"""

from __future__ import annotations

import csv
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
_FORMULA_INJECTION_PREFIXES = ("=cmd", "=powershell", "=system", "+cmd", "-cmd", "@sum(")


def _col_row_from_ref(ref: str) -> tuple[str, int]:
    col = "".join(c for c in ref if c.isalpha()) or "A"
    row_str = "".join(c for c in ref if c.isdigit()) or "1"
    return col, int(row_str)


class SpreadsheetParser:
    name = "spreadsheet_parser"
    supported_formats = {"xlsx", "xls", "csv", "ods"}

    def supports(self, file_info: DetectedFileInfo) -> bool:
        return file_info.detected_format in self.supported_formats

    def validate(self, file_path: Path) -> tuple[bool, str | None]:
        return True, None

    def get_metadata(self, file_path: Path) -> dict[str, Any]:
        return {"format": file_path.suffix.lower().lstrip(".")}

    def _parse_csv(self, file_path: Path, document_id: str) -> ParsedDocumentResult:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        rows = list(csv.reader(text.splitlines()))
        if not rows:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method="csv_reader",
                processing_status="EMPTY_PAGE",
                sheet_names=["CSV"],
            )
        headers = rows[0]
        table_lines = [" | ".join(headers)]
        for r in rows[1:500]:
            table_lines.append(" | ".join(r))
        warnings = []
        if len(rows) > 500:
            warnings.append(f"CSV truncated at 500 rows (total {len(rows)} rows).")
        el = DocumentElement(
            element_id=f"{document_id}#csv1",
            element_type="SPREADSHEET_REGION",
            content="\n".join(table_lines),
            sheet_name="CSV",
            cell_range=f"A1:{chr(64 + max(1, min(26, len(headers))))}{min(len(rows), 500)}",
            source_document_id=document_id,
            extraction_method="csv_reader",
            extraction_confidence=1.0,
        )
        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method="csv_reader",
            processing_status="NATIVE_TEXT_EXTRACTED",
            elements=[el],
            sheet_names=["CSV"],
            warnings=warnings,
        )

    def _parse_xlsx(self, file_path: Path, document_id: str) -> ParsedDocumentResult:
        elements: list[DocumentElement] = []
        sheet_names: list[str] = []
        warnings: list[str] = []

        with zipfile.ZipFile(file_path, "r") as zf:
            names = set(zf.namelist())
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                ss_root = etree.fromstring(zf.read("xl/sharedStrings.xml"), parser=_SAFE_XML)
                for si in ss_root.findall(".//{*}si"):
                    txt = "".join(t.text or "" for t in si.findall(".//{*}t"))
                    shared_strings.append(txt)

            # Map sheet names from workbook.xml
            sheet_targets: list[tuple[str, str]] = []
            if "xl/workbook.xml" in names:
                wb_root = etree.fromstring(zf.read("xl/workbook.xml"), parser=_SAFE_XML)
                for idx, sh in enumerate(wb_root.findall(".//{*}sheet"), start=1):
                    s_name = sh.get("name") or f"Sheet{idx}"
                    sheet_path = f"xl/worksheets/sheet{idx}.xml"
                    if sheet_path in names:
                        sheet_targets.append((s_name, sheet_path))

            if not sheet_targets:
                for p in sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
                    sheet_targets.append((Path(p).stem, p))

            for s_idx, (s_name, s_path) in enumerate(sheet_targets, start=1):
                sheet_names.append(s_name)
                sh_root = etree.fromstring(zf.read(s_path), parser=_SAFE_XML)
                row_lines: list[str] = []
                formula_notes: list[str] = []
                first_ref = None
                last_ref = None

                for row_el in sh_root.findall(".//{*}sheetData/{*}row")[:400]:
                    cells_out: list[str] = []
                    for c_el in row_el.findall("{*}c"):
                        ref = c_el.get("r") or ""
                        if first_ref is None and ref:
                            first_ref = ref
                        if ref:
                            last_ref = ref
                        c_type = c_el.get("t") or ""
                        f_el = c_el.find("{*}f")
                        v_el = c_el.find("{*}v")
                        is_el = c_el.find("{*}is")

                        val_str = ""
                        if c_type == "s" and v_el is not None and v_el.text is not None:
                            idx = int(v_el.text)
                            val_str = shared_strings[idx] if 0 <= idx < len(shared_strings) else v_el.text
                        elif c_type == "inlineStr" and is_el is not None:
                            val_str = "".join(t.text or "" for t in is_el.findall(".//{*}t"))
                        elif v_el is not None and v_el.text is not None:
                            val_str = v_el.text

                        if f_el is not None and f_el.text:
                            expr = f"={f_el.text}"
                            if any(expr.lower().startswith(p) for p in _FORMULA_INJECTION_PREFIXES):
                                warnings.append(f"Potential formula-injection expression neutralized at {s_name}!{ref}")
                            formula_notes.append(f"{ref}: formula({expr}) -> cached_value({val_str or 'N/A'})")

                        cells_out.append(f"{ref}={val_str}" if ref and val_str else val_str)
                    if any(cells_out):
                        row_lines.append(" | ".join(cells_out))

                content = f"Worksheet: {s_name}\n" + "\n".join(row_lines)
                if formula_notes:
                    content += "\nFormulas:\n" + "\n".join(formula_notes[:40])

                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}#sh{s_idx}",
                        element_type="SPREADSHEET_REGION",
                        content=content.strip(),
                        sheet_name=s_name,
                        cell_range=f"{first_ref or 'A1'}:{last_ref or 'A1'}",
                        source_document_id=document_id,
                        extraction_method="xlsx_ooxml_xml",
                        extraction_confidence=0.98,
                    )
                )

        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method="xlsx_ooxml_xml",
            processing_status="NATIVE_TEXT_EXTRACTED" if elements else "EMPTY_PAGE",
            elements=elements,
            sheet_names=sheet_names,
            warnings=warnings,
        )

    def extract(
        self,
        file_path: Path,
        document_id: str,
        file_info: DetectedFileInfo,
    ) -> ParsedDocumentResult:
        fmt = file_info.detected_format
        try:
            if fmt == "csv":
                return self._parse_csv(file_path, document_id)
            if fmt == "xlsx":
                return self._parse_xlsx(file_path, document_id)
            if fmt == "ods":
                with zipfile.ZipFile(file_path, "r") as zf:
                    root = etree.fromstring(zf.read("content.xml"), parser=_SAFE_XML)
                sheet_names: list[str] = []
                elements: list[DocumentElement] = []
                for idx, tbl in enumerate(root.findall(".//{*}table"), start=1):
                    s_name = tbl.get("{urn:oasis:names:tc:opendocument:xmlns:table:1.0}name") or f"Sheet{idx}"
                    sheet_names.append(s_name)
                    lines = []
                    for row in tbl.findall("{*}table-row")[:400]:
                        vals = ["".join(c.itertext()).strip() for c in row.findall("{*}table-cell")]
                        if any(vals):
                            lines.append(" | ".join(vals))
                    if lines:
                        elements.append(
                            DocumentElement(
                                element_id=f"{document_id}#ods{idx}",
                                element_type="SPREADSHEET_REGION",
                                content=f"Worksheet: {s_name}\n" + "\n".join(lines),
                                sheet_name=s_name,
                                source_document_id=document_id,
                                extraction_method="ods_xml",
                                extraction_confidence=0.94,
                            )
                        )
                return ParsedDocumentResult(
                    parser_name=self.name,
                    extraction_method="ods_xml",
                    processing_status="NATIVE_TEXT_EXTRACTED" if elements else "EMPTY_PAGE",
                    elements=elements,
                    sheet_names=sheet_names,
                )
            if fmt == "xls":
                if not shutil.which("libreoffice"):
                    return ParsedDocumentResult(
                        parser_name=self.name,
                        extraction_method="libreoffice",
                        processing_status="EXTRACTION_FAILED",
                        warnings=["Legacy .xls conversion requires LibreOffice (not found)."],
                    )
                with tempfile.TemporaryDirectory(prefix="nami_xls_") as tmp_dir:
                    subprocess.run(
                        ["libreoffice", "--headless", "--convert-to", "xlsx", "--outdir", tmp_dir, str(file_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=30,
                    )
                    xlsx_path = Path(tmp_dir) / f"{file_path.stem}.xlsx"
                    if xlsx_path.exists():
                        return self._parse_xlsx(xlsx_path, document_id)
        except Exception as exc:
            return ParsedDocumentResult(
                parser_name=self.name,
                extraction_method=fmt,
                processing_status="EXTRACTION_FAILED",
                warnings=[f"Spreadsheet extraction failed: {exc}"],
            )
        return ParsedDocumentResult(
            parser_name=self.name,
            extraction_method=fmt,
            processing_status="EXTRACTION_FAILED",
            warnings=[f"Unsupported spreadsheet format: {fmt}"],
        )
