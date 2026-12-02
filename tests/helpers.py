"""Build small real files in memory for tests."""

from __future__ import annotations

import io
import zipfile

import pymupdf
from docx import Document

LOREM = (
    "Importers must submit a report on the emissions embedded in the goods they bring in. "
    "The report is checked by an accredited verifier who is independent of the importer. "
    "Evidence supporting the figures must be kept for several years and shown on request."
)


def make_pdf(pages: list[list[tuple[str, float, bool]]], header: str | None = None) -> bytes:
    """Each page is a list of (text, font size, bold). A repeated header/footer is optional."""
    doc = pymupdf.open()
    for n, items in enumerate(pages, start=1):
        page = doc.new_page()
        if header:
            page.insert_text((72, 30), header, fontsize=9)
            page.insert_text((280, 815), f"Page {n}", fontsize=9)
        y = 80.0
        for text, size, bold in items:
            font = "hebo" if bold else "helv"
            if size > 11 or bold:
                page.insert_text((72, y), text, fontsize=size, fontname=font)
                y += size * 2.0
            else:
                rect = pymupdf.Rect(72, y, 520, y + 120)
                page.insert_textbox(rect, text, fontsize=size, fontname=font)
                y += 130
        # keep the page non-empty even when items is empty
    data = doc.tobytes()
    doc.close()
    return data


def make_encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user-pw", owner_pw="owner-pw"
    )
    doc.close()
    return data


def make_image_only_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(pymupdf.Rect(72, 72, 272, 172), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(paragraphs: list[tuple[str, str]], table: list[list[str]] | None = None) -> bytes:
    """paragraphs: (style, text), e.g. ("Heading 1", "Scope")."""
    d = Document()
    for style, text in paragraphs:
        if style.startswith("Heading"):
            d.add_heading(text, level=int(style.split()[-1]))
        else:
            d.add_paragraph(text)
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_zip_bomb_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
        zf.writestr("word/media/big.bin", b"\x00" * (20 * 1024 * 1024))
    return buf.getvalue()
