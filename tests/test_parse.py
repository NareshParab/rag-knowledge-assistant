from __future__ import annotations

import pytest

from rag.errors import RejectedFileError
from rag.ingest.parse import _join_lines, parse_document
from tests.helpers import (
    LOREM,
    make_docx,
    make_encrypted_pdf,
    make_image_only_pdf,
    make_pdf,
)


def test_join_lines_repairs_hyphenation_and_spacing():
    assert _join_lines(["The emis-", "sions are  reported", "annually."]) == (
        "The emissions are reported annually."
    )
    assert _join_lines(["well-", "Known"]) == "well- Known"  # not a split word


def test_pdf_headings_pages_and_header_footer_removal():
    pages = [
        [("Article 1", 14, True), ("Scope", 12, True), (LOREM, 11, False)],
        [(LOREM, 11, False)],
        [("Article 2", 14, True), ("Definitions", 12, True), (LOREM, 11, False)],
        [(LOREM, 11, False)],
    ]
    pdf = make_pdf(pages, header="ACME REGULATION 2026")
    doc = parse_document("pdf", pdf, "reg.pdf")

    assert doc.page_count == 4
    texts = " ".join(b.text for b in doc.blocks)
    assert "ACME REGULATION" not in texts  # repeated header removed
    assert "Page 1" not in texts  # footer removed

    headings = [(b.text, b.level, b.page) for b in doc.blocks if b.kind == "heading"]
    assert headings == [("Article 1: Scope", 3, 1), ("Article 2: Definitions", 3, 3)]
    paras = [b for b in doc.blocks if b.kind == "para"]
    assert {b.page for b in paras} == {1, 2, 3, 4}
    assert all(b.text.startswith("Importers must submit") for b in paras)


def test_pdf_size_based_headings_get_levels():
    pdf = make_pdf([[("Big Title", 20, True), ("Sub heading", 14, True), (LOREM, 11, False)]])
    doc = parse_document("pdf", pdf, "x.pdf")
    levels = {b.text: b.level for b in doc.blocks if b.kind == "heading"}
    assert levels["Big Title"] < levels["Sub heading"]


def test_encrypted_pdf_is_rejected():
    with pytest.raises(RejectedFileError, match="password"):
        parse_document("pdf", make_encrypted_pdf(), "x.pdf")


def test_corrupt_pdf_is_rejected():
    with pytest.raises(RejectedFileError):
        parse_document("pdf", b"%PDF-1.7\nthis is garbage", "x.pdf")


def test_image_only_pdf_warns_about_scans():
    doc = parse_document("pdf", make_image_only_pdf(), "scan.pdf")
    assert doc.blocks == []
    assert any("scanned" in w.lower() for w in doc.warnings)


def test_docx_headings_paragraphs_and_tables():
    data = make_docx(
        [("Heading 1", "Scope"), ("Normal", LOREM), ("Heading 2", "Detail"), ("Normal", "More.")],
        table=[["Gas", "Factor"], ["CO2", "1"]],
    )
    doc = parse_document("docx", data, "x.docx")
    kinds = [(b.kind, b.level) for b in doc.blocks]
    assert kinds[:2] == [("heading", 1), ("para", 0)]
    assert ("heading", 2) in kinds
    table = next(b for b in doc.blocks if b.kind == "table")
    assert table.text == "Gas | Factor\nGas: CO2 | Factor: 1"


def test_markdown_headings_and_code_fences():
    md = b"# Top\n\nPara one\ncontinues.\n\n## Sub\n\n```\n# not a heading\n```\n"
    doc = parse_document("md", md, "x.md")
    heads = [(b.text, b.level) for b in doc.blocks if b.kind == "heading"]
    assert heads == [("Top", 1), ("Sub", 2)]
    assert doc.blocks[1].text == "Para one\ncontinues."
    assert "# not a heading" in doc.blocks[-1].text


def test_text_file_detects_legal_and_caps_headings():
    txt = b"CHAPTER II\n\nBody text here.\n\nGENERAL PROVISIONS\n\nMore body."
    doc = parse_document("txt", txt, "x.txt")
    heads = [b.text for b in doc.blocks if b.kind == "heading"]
    assert heads == ["CHAPTER II", "General Provisions"]


def test_title_falls_back_to_filename():
    doc = parse_document("txt", b"just a paragraph of text.", "my-notes.txt")
    assert doc.title == "my-notes"
