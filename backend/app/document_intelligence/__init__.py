"""NAMI Mode A: Universal Document Intelligence Engine."""

from .answer_engine import (
    answer_workspace_question,
    compare_workspace_documents,
    extract_structured_info,
    summarize_workspace_documents,
)
from .archive_parser import SafeArchiveParser
from .document_indexer import WorkspaceIndexer
from .document_models import (
    DocumentElement,
    ExtractionStatus,
    UnifiedDocument,
    WorkspaceAskRequest,
    WorkspaceCompareRequest,
    WorkspaceCreateRequest,
    WorkspaceExtractRequest,
    WorkspaceSummarizeRequest,
)
from .file_detector import ALL_KNOWN_EXTENSIONS, DetectedFileInfo, detect_file
from .image_parser import ImageParser
from .media_parser import MediaParser
from .office_parser import OfficeDocumentParser
from .parser_registry import ParsedDocumentResult, ParserRegistry
from .pdf_parser import PDFParser
from .presentation_parser import PresentationParser
from .source_code_parser import SourceCodeParser
from .spreadsheet_parser import SpreadsheetParser
from .structured_data_parser import StructuredDataParser
from .workspace_manager import WorkspaceManager, resolve_workspace_dir, validate_workspace_id


def create_default_parser_registry() -> ParserRegistry:
    """Create the extensible ParserRegistry with all verified format parsers."""
    reg = ParserRegistry()
    reg.register(PDFParser())
    reg.register(OfficeDocumentParser())
    reg.register(SpreadsheetParser())
    reg.register(PresentationParser())
    reg.register(ImageParser())
    reg.register(StructuredDataParser())
    reg.register(SourceCodeParser())
    reg.register(MediaParser())
    reg.register(SafeArchiveParser(reg))
    return reg


__all__ = [
    "ALL_KNOWN_EXTENSIONS",
    "DetectedFileInfo",
    "DocumentElement",
    "ExtractionStatus",
    "ImageParser",
    "MediaParser",
    "OfficeDocumentParser",
    "PDFParser",
    "ParsedDocumentResult",
    "ParserRegistry",
    "PresentationParser",
    "SafeArchiveParser",
    "SourceCodeParser",
    "SpreadsheetParser",
    "StructuredDataParser",
    "UnifiedDocument",
    "WorkspaceAskRequest",
    "WorkspaceCompareRequest",
    "WorkspaceCreateRequest",
    "WorkspaceExtractRequest",
    "WorkspaceIndexer",
    "WorkspaceManager",
    "WorkspaceSummarizeRequest",
    "answer_workspace_question",
    "compare_workspace_documents",
    "create_default_parser_registry",
    "detect_file",
    "extract_structured_info",
    "resolve_workspace_dir",
    "summarize_workspace_documents",
    "validate_workspace_id",
]
