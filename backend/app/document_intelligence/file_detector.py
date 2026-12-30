"""Strict file detection, magic-byte validation, and unsafe-executable rejection."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

OFFICE_TEXT_FORMATS = {"pdf", "docx", "doc", "txt", "rtf", "odt", "md", "html", "xml"}
PRESENTATION_FORMATS = {"pptx", "ppt"}
SPREADSHEET_FORMATS = {"xlsx", "xls", "csv", "ods"}
IMAGE_FORMATS = {"png", "jpg", "jpeg", "webp", "tiff", "bmp"}
STRUCTURED_FORMATS = {"json", "jsonl", "yaml", "yml"}
SOURCE_CODE_FORMATS = {
    "py", "js", "ts", "jsx", "tsx", "java", "c", "cpp", "h", "sql", "sh", "css", "scss",
}
AUDIO_FORMATS = {"wav", "mp3", "m4a", "flac", "ogg"}
VIDEO_FORMATS = {"mp4", "mov", "webm"}
ARCHIVE_FORMATS = {"zip"}

ALL_KNOWN_EXTENSIONS = (
    OFFICE_TEXT_FORMATS
    | PRESENTATION_FORMATS
    | SPREADSHEET_FORMATS
    | IMAGE_FORMATS
    | STRUCTURED_FORMATS
    | SOURCE_CODE_FORMATS
    | AUDIO_FORMATS
    | VIDEO_FORMATS
    | ARCHIVE_FORMATS
)

BLOCKED_EXECUTABLE_EXTENSIONS = {
    "exe", "dll", "so", "dylib", "elf", "bin", "msi", "bat", "cmd", "ps1", "vbs", "scr", "com", "appimage",
}

TEXT_LIKE_FORMATS = (
    {"txt", "md", "html", "xml", "rtf", "csv", "json", "jsonl", "yaml", "yml"}
    | SOURCE_CODE_FORMATS
)


@dataclass
class DetectedFileInfo:
    filename: str
    extension: str
    detected_format: str
    mime_type: str
    file_size: int
    is_supported: bool
    rejection_reason: str | None = None


def _has_binary_executable_header(header: bytes) -> bool:
    return (
        header.startswith(b"MZ")  # PE/EXE/DLL
        or header.startswith(b"\x7fELF")  # Linux ELF
        or header.startswith(b"\xcf\xfa\xed\xfe")  # Mach-O
        or header.startswith(b"\xfe\xed\xfa\xcf")
        or header.startswith(b"\xca\xfe\xba\xbe")
    )


def validate_content_signature(ext: str, content: bytes) -> tuple[bool, str | None]:
    """Verify content magic bytes match the claimed format and block disguised executables."""
    if not content:
        return False, "File is empty."

    head = content[:4096]
    if _has_binary_executable_header(head):
        return False, "Executable binaries are strictly rejected for security."

    if ext == "pdf":
        if not head.lstrip().startswith(b"%PDF"):
            return False, "File content does not match PDF signature (%PDF)."
        return True, None

    if ext in ("docx", "xlsx", "pptx", "odt", "ods", "zip"):
        if not head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            return False, f"File content does not match ZIP/OOXML signature for '.{ext}'."
        return True, None

    if ext in ("doc", "xls", "ppt"):
        # Legacy OLE2 Compound File Binary Format
        if not head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            return False, f"File content does not match legacy Office OLE signature for '.{ext}'."
        return True, None

    if ext == "png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            return False, "File content does not match PNG signature."
        return True, None

    if ext in ("jpg", "jpeg"):
        if not head.startswith(b"\xff\xd8\xff"):
            return False, "File content does not match JPEG signature."
        return True, None

    if ext == "webp":
        if not (len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
            return False, "File content does not match WEBP signature."
        return True, None

    if ext == "tiff":
        if not (head.startswith(b"II*\x00") or head.startswith(b"MM\x00*")):
            return False, "File content does not match TIFF signature."
        return True, None

    if ext == "bmp":
        if not head.startswith(b"BM"):
            return False, "File content does not match BMP signature."
        return True, None

    if ext == "rtf":
        if not head.lstrip().startswith(b"{\\rtf"):
            return False, "File content does not match RTF header."
        return True, None

    if ext in TEXT_LIKE_FORMATS:
        if b"\x00" in head:
            return False, f"Binary null bytes detected inside text/code file '.{ext}'."
        return True, None

    if ext == "wav":
        if not (len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"):
            return False, "File content does not match WAV signature."
        return True, None

    if ext == "ogg":
        if not head.startswith(b"OggS"):
            return False, "File content does not match OGG signature."
        return True, None

    if ext == "flac":
        if not head.startswith(b"fLaC"):
            return False, "File content does not match FLAC signature."
        return True, None

    if ext == "mp3":
        if not (head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)):
            return False, "File content does not match MP3 signature."
        return True, None

    if ext in ("mp4", "m4a", "mov"):
        if len(head) >= 8 and head[4:8] == b"ftyp":
            return True, None
        return False, f"File content does not match ISO media container signature for '.{ext}'."

    if ext == "webm":
        if not head.startswith(b"\x1a\x45\xdf\xa3"):
            return False, "File content does not match WEBM/EBML signature."
        return True, None

    return False, f"Unsupported format '.{ext}'."


def detect_file(filename: str, content: bytes, declared_mime: str | None = None) -> DetectedFileInfo:
    """Inspect extension, MIME type, and magic bytes before allowing parsing."""
    ext = Path(filename).suffix.lower().lstrip(".")
    guessed_mime, _ = mimetypes.guess_type(filename)
    mime = declared_mime or guessed_mime or "application/octet-stream"

    if not ext:
        return DetectedFileInfo(
            filename=filename,
            extension="",
            detected_format="unknown",
            mime_type=mime,
            file_size=len(content),
            is_supported=False,
            rejection_reason="Missing file extension.",
        )

    if ext in BLOCKED_EXECUTABLE_EXTENSIONS:
        return DetectedFileInfo(
            filename=filename,
            extension=ext,
            detected_format=ext,
            mime_type=mime,
            file_size=len(content),
            is_supported=False,
            rejection_reason=f"Executable format '.{ext}' is blocked for security.",
        )

    if ext not in ALL_KNOWN_EXTENSIONS:
        return DetectedFileInfo(
            filename=filename,
            extension=ext,
            detected_format=ext,
            mime_type=mime,
            file_size=len(content),
            is_supported=False,
            rejection_reason=f"Unsupported file format '.{ext}'.",
        )

    ok, reason = validate_content_signature(ext, content)
    return DetectedFileInfo(
        filename=filename,
        extension=ext,
        detected_format=("yaml" if ext == "yml" else ext),
        mime_type=mime,
        file_size=len(content),
        is_supported=ok,
        rejection_reason=reason,
    )
