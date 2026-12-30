"""Unified Document Intelligence models and extraction statuses (Mode A)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ElementType = Literal[
    "TEXT",
    "HEADING",
    "TABLE",
    "IMAGE",
    "EQUATION",
    "CODE",
    "TRANSCRIPT",
    "SLIDE",
    "SPREADSHEET_REGION",
    "METADATA",
]

ExtractionStatus = Literal[
    "NATIVE_TEXT_EXTRACTED",
    "OCR_TEXT_EXTRACTED",
    "PARTIALLY_EXTRACTED",
    "EMPTY_PAGE",
    "ENCRYPTED_PDF",
    "UNSUPPORTED_PDF",
    "EXTRACTION_FAILED",
]


class DocumentElement(BaseModel):
    element_id: str
    element_type: ElementType = "TEXT"
    content: str
    page_number: int | None = None
    slide_number: int | None = None
    sheet_name: str | None = None
    cell_range: str | None = None
    bounding_box: list[float] | None = None
    source_document_id: str
    extraction_method: str = "native"
    extraction_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class UnifiedDocument(BaseModel):
    document_id: str
    workspace_id: str
    owner_id: str
    filename: str
    detected_format: str
    mime_type: str
    file_size: int
    document_hash: str
    parser_name: str
    extraction_method: str
    processing_status: ExtractionStatus
    page_count: int | None = None
    slide_count: int | None = None
    sheet_names: list[str] = Field(default_factory=list)
    upload_timestamp: str
    warnings: list[str] = Field(default_factory=list)
    elements: list[DocumentElement] = Field(default_factory=list)


class WorkspaceCreateRequest(BaseModel):
    name: str = Field(default="My Document Workspace", min_length=1, max_length=100)


class WorkspaceAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    language: str = "en"
    document_ids: list[str] | None = None
    explain_level: Literal["default", "simple", "beginner", "technical", "step_by_step"] = "default"


class WorkspaceSummarizeRequest(BaseModel):
    document_ids: list[str] | None = None
    style: Literal["short", "detailed", "section_wise", "overview"] = "short"
    language: str = "en"


class WorkspaceCompareRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=2, max_length=6)
    focus: str | None = Field(default=None, max_length=400)
    language: str = "en"


class WorkspaceExtractRequest(BaseModel):
    document_ids: list[str] | None = None
    extract_kind: Literal[
        "key_points", "tables", "dates", "names", "formulas", "definitions", "action_items", "study_notes", "mcqs"
    ] = "key_points"
    language: str = "en"
