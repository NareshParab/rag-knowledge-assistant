from __future__ import annotations

import pytest

from rag.config import Settings
from rag.errors import RejectedFileError
from rag.ingest.validate import sanitize_filename, validate_upload
from tests.helpers import make_docx, make_pdf, make_zip_bomb_docx

S = Settings(embedder="fake", _env_file=None)


def test_accepts_each_supported_type():
    pdf = make_pdf([[("Hello world body text.", 11, False)]])
    assert validate_upload("a.pdf", pdf, S).kind == "pdf"
    assert validate_upload("a.docx", make_docx([("Normal", "hi")]), S).kind == "docx"
    assert validate_upload("a.md", b"# Title\n\nbody", S).kind == "md"
    assert validate_upload("A.TXT", b"plain text", S).kind == "txt"


def test_hash_and_size_are_reported():
    vf = validate_upload("a.txt", b"abc", S)
    assert vf.size == 3
    assert vf.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize(
    ("name", "data", "fragment"),
    [
        ("a.txt", b"", "empty"),
        ("a.exe", b"MZ....", "Unsupported"),
        ("noext", b"hello", "Unsupported"),
        ("a.pdf", b"this is not a pdf", "Not a valid PDF"),
        ("a.docx", b"not a zip at all", "Not a valid .docx"),
        ("a.txt", b"abc\x00def" * 10, "binary"),
        ("a.txt", "caf\u00e9".encode("latin-1"), "UTF-8"),
    ],
)
def test_rejects_bad_files(name, data, fragment):
    with pytest.raises(RejectedFileError) as exc:
        validate_upload(name, data, S)
    assert fragment.lower() in exc.value.reason.lower()


def test_rejects_oversized_file():
    small = Settings(max_upload_bytes=2048, embedder="fake", _env_file=None)
    with pytest.raises(RejectedFileError, match="larger than"):
        validate_upload("a.txt", b"x" * 4096, small)


def test_rejects_decompression_bomb():
    with pytest.raises(RejectedFileError, match=r"bomb|unsafe"):
        validate_upload("bomb.docx", make_zip_bomb_docx(), S)


def test_rejects_docx_missing_required_parts():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "x")
    with pytest.raises(RejectedFileError, match=r"Not a valid \.docx"):
        validate_upload("a.docx", buf.getvalue(), S)


def test_rejects_zip_slip_paths():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<d/>")
        zf.writestr("../evil.txt", "x")
    with pytest.raises(RejectedFileError, match="unsafe"):
        validate_upload("a.docx", buf.getvalue(), S)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\doc.docx", "doc.docx"),
        ("we\x00ird\nname.txt", "weirdname.txt"),
        ("", "upload"),
        (None, "upload"),
        ("...", "upload"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


def test_filename_is_sanitised_in_result():
    vf = validate_upload("../../x/evil.txt", b"hi", S)
    assert vf.filename == "evil.txt"
