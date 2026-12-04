"""Upload validation. File type is decided from the content, never from the name alone."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass

from rag.config import Settings
from rag.errors import RejectedFileError

_KINDS = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".markdown": "md", ".txt": "txt"}
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MAX_RATIO = 250  # a legitimate document never compresses this well; a zip bomb does


@dataclass(frozen=True)
class ValidatedFile:
    filename: str
    kind: str
    sha256: str
    size: int


def sanitize_filename(name: str | None) -> str:
    """Keep only a safe base name: no directories, no control characters, bounded length."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = _CONTROL.sub("", base).strip().strip(".")
    return (base[:150] or "upload").strip()


def _check_docx(data: bytes, settings: Settings) -> None:
    if not data.startswith(b"PK\x03\x04") or not zipfile.is_zipfile(io.BytesIO(data)):
        raise RejectedFileError(
            "Not a valid .docx file (it may be corrupted or password-protected)."
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > settings.max_zip_entries:
                raise RejectedFileError("The .docx file contains too many parts.")
            total = 0
            for info in infos:
                n = info.filename
                if n.startswith(("/", "\\")) or ".." in n.replace("\\", "/").split("/"):
                    raise RejectedFileError("The .docx file contains unsafe paths.")
                total += info.file_size
                if info.compress_size and info.file_size / info.compress_size > _MAX_RATIO:
                    raise RejectedFileError("The .docx file looks like a decompression bomb.")
            if total > settings.max_docx_uncompressed_bytes:
                raise RejectedFileError("The .docx file expands to an unsafe size.")
            names = set(zf.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise RejectedFileError("Not a valid .docx file.")
    except zipfile.BadZipFile as exc:
        raise RejectedFileError("Not a valid .docx file (corrupted).") from exc


def _check_text(data: bytes) -> None:
    if b"\x00" in data[:8192]:
        raise RejectedFileError("This looks like a binary file, not text.")
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RejectedFileError("Text files must be UTF-8 encoded.") from exc


def validate_upload(filename: str | None, data: bytes, settings: Settings) -> ValidatedFile:
    safe = sanitize_filename(filename)
    if not data:
        raise RejectedFileError("The file is empty.")
    if len(data) > settings.max_upload_bytes:
        mb = settings.max_upload_bytes // (1024 * 1024)
        raise RejectedFileError(f"The file is larger than the {mb} MB limit.")

    ext = ("." + safe.rsplit(".", 1)[-1].lower()) if "." in safe else ""
    kind = _KINDS.get(ext)
    if kind is None:
        raise RejectedFileError("Unsupported file type. Use PDF, DOCX, Markdown or TXT.")

    if kind == "pdf":
        if b"%PDF-" not in data[:1024]:
            raise RejectedFileError("Not a valid PDF file.")
    elif kind == "docx":
        _check_docx(data, settings)
    else:
        _check_text(data)

    return ValidatedFile(
        filename=safe, kind=kind, sha256=hashlib.sha256(data).hexdigest(), size=len(data)
    )
