"""Turn a file into an ordered list of blocks: headings, paragraphs and tables, with page numbers.

PDF headings are inferred from font size, boldness and legal-style numbering ("Article 3",
"Chapter II"). Repeated page headers and footers are removed so they do not pollute search.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field

from rag.errors import RejectedFileError

MAX_PDF_PAGES = 2000

_LEGAL = re.compile(
    r"^(?P<kw>chapter|title|part|annex|appendix|section|article)\s+"
    r"(?P<num>[ivxlcdm]+|\d+[a-z]?)\b",
    re.IGNORECASE,
)
_LEGAL_LEVEL = {
    "chapter": 1,
    "title": 1,
    "part": 1,
    "annex": 1,
    "appendix": 1,
    "section": 2,
    "article": 3,
}
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,4}(\s*(/|of)\s*\d{1,4})?$", re.IGNORECASE)


@dataclass
class Block:
    kind: str  # "heading" | "para" | "table"
    text: str
    page: int | None = None
    level: int = 0  # headings only: 1 is the top level


@dataclass
class ParsedDocument:
    title: str
    blocks: list[Block]
    page_count: int | None
    warnings: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    return re.sub(r"[ \t\xa0]+", " ", text).strip()


def _join_lines(lines: list[str]) -> str:
    """Join wrapped lines, repairing words split by a trailing hyphen."""
    out = ""
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line
        else:
            out += " " + line
    return _clean(out)


# ---------------------------------------------------------------- PDF


@dataclass
class _Raw:
    page: int
    text: str
    size: float
    bold: float
    y0: float
    y1: float
    page_h: float


def _norm_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower()).strip()


def _parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted files raise several different errors
        raise RejectedFileError("The PDF could not be read (it may be corrupted).") from exc
    if doc.needs_pass:
        raise RejectedFileError("The PDF is password-protected.")
    if doc.page_count > MAX_PDF_PAGES:
        raise RejectedFileError(f"The PDF has more than {MAX_PDF_PAGES} pages.")

    raws: list[_Raw] = []
    for pno in range(doc.page_count):
        page = doc[pno]
        page_h = float(page.rect.height) or 1.0
        for b in page.get_text("dict").get("blocks", []):
            if b.get("type") != 0:
                continue
            line_texts: list[str] = []
            sizes: list[tuple[float, int]] = []
            bold_chars = 0
            total_chars = 0
            for ln in b.get("lines", []):
                spans = ln.get("spans", [])
                line_texts.append("".join(s.get("text", "") for s in spans))
                for s in spans:
                    n = len(s.get("text", "").strip())
                    if not n:
                        continue
                    sizes.append((float(s.get("size", 0)), n))
                    total_chars += n
                    if (int(s.get("flags", 0)) & 16) or "bold" in str(s.get("font", "")).lower():
                        bold_chars += n
            text = _join_lines(line_texts)
            if not text or not total_chars:
                continue
            avg = sum(sz * n for sz, n in sizes) / total_chars
            _, y0, _, y1 = b["bbox"]
            raws.append(_Raw(pno + 1, text, avg, bold_chars / total_chars, y0, y1, page_h))

    page_count = doc.page_count
    meta_title = _clean((doc.metadata or {}).get("title") or "")
    doc.close()

    # Drop repeated headers/footers and bare page numbers.
    edge_counts: Counter[str] = Counter()
    for r in raws:
        if r.y1 < 0.09 * r.page_h or r.y0 > 0.91 * r.page_h:
            edge_counts[_norm_key(r.text)] += 1
    repeat_min = max(3, int(0.3 * page_count))
    kept: list[_Raw] = []
    for r in raws:
        at_edge = r.y1 < 0.09 * r.page_h or r.y0 > 0.91 * r.page_h
        if at_edge and (_PAGE_NUMBER.match(r.text) or edge_counts[_norm_key(r.text)] >= repeat_min):
            continue
        kept.append(r)

    warnings: list[str] = []
    chars = sum(len(r.text) for r in kept)
    if page_count and chars / page_count < 100:
        warnings.append(
            "Very little text was found. This may be a scanned PDF (OCR is not supported yet)."
        )
    if not kept:
        return ParsedDocument(_title_from(filename, meta_title, []), [], page_count, warnings)

    # Body font size: the most common size, weighted by characters.
    weights: Counter[float] = Counter()
    for r in kept:
        weights[round(r.size, 1)] += len(r.text)
    body = weights.most_common(1)[0][0]

    def is_heading(r: _Raw) -> bool:
        if len(r.text) > 150:
            return False
        if _LEGAL.match(r.text) and len(r.text) <= 120:
            return True
        if r.size >= body * 1.15:
            return True
        return r.bold >= 0.8 and len(r.text) <= 100 and not r.text.endswith((".", ";", ","))

    heading_sizes = sorted(
        {round(r.size, 1) for r in kept if is_heading(r) and not _LEGAL.match(r.text)}, reverse=True
    )

    blocks: list[Block] = []
    for r in kept:
        if not is_heading(r):
            blocks.append(Block("para", r.text, r.page))
            continue
        m = _LEGAL.match(r.text)
        if m:
            level = _LEGAL_LEVEL[m.group("kw").lower()]
        else:
            rank = (
                heading_sizes.index(round(r.size, 1)) + 1
                if round(r.size, 1) in heading_sizes
                else 1
            )
            level = min(rank, 4)
        # "Article 3" followed by its title ("Definitions") is one heading, not two.
        prev = blocks[-1] if blocks else None
        if (
            prev is not None
            and prev.kind == "heading"
            and prev.page == r.page
            and _LEGAL.match(prev.text)
            and not m
            and len(prev.text) < 60
        ):
            prev.text = f"{prev.text}: {r.text}"
            continue
        blocks.append(Block("heading", r.text, r.page, level))

    return ParsedDocument(_title_from(filename, meta_title, blocks), blocks, page_count, warnings)


def _title_from(filename: str, meta_title: str, blocks: list[Block]) -> str:
    if len(meta_title) >= 4 and not meta_title.lower().startswith(("microsoft word", "untitled")):
        return meta_title[:200]
    for b in blocks:
        if b.kind == "heading" and len(b.text) >= 4:
            return b.text[:200]
    return filename.rsplit(".", 1)[0][:200]


# ---------------------------------------------------------------- DOCX


def _parse_docx(data: bytes, filename: str) -> ParsedDocument:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        raise RejectedFileError("The .docx file could not be read.") from exc

    blocks: list[Block] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = _clean(para.text)
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            m = re.match(r"heading\s*(\d)", style, re.IGNORECASE)
            if m:
                blocks.append(Block("heading", text, None, min(int(m.group(1)), 6)))
            elif style.lower() == "title":
                blocks.append(Block("heading", text, None, 1))
            elif _LEGAL.match(text) and len(text) <= 120:
                blocks.append(
                    Block(
                        "heading", text, None, _LEGAL_LEVEL[_LEGAL.match(text).group("kw").lower()]
                    )
                )  # type: ignore[union-attr]
            else:
                blocks.append(Block("para", text, None))
        elif tag == "tbl":
            table = Table(child, doc)
            rows = []
            header: list[str] = []
            for row in table.rows:
                cells = []
                for c in row.cells:
                    t = _clean(c.text)
                    if t and (not cells or cells[-1] != t):  # merged cells repeat their text
                        cells.append(t)
                if not cells:
                    continue
                if not rows and len(cells) >= 2 and all(len(h) <= 40 for h in cells):
                    header = cells
                    rows.append(" | ".join(cells))
                elif header and len(cells) == len(header):
                    # name each cell by its column: a row "1 | Direct emissions" becomes
                    # "Scope: 1 | What: Direct emissions", which matches "what does Scope 1 cover"
                    rows.append(" | ".join(f"{h}: {c}" for h, c in zip(header, cells, strict=True)))
                else:
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block("table", "\n".join(rows), None))
    title = _clean(doc.core_properties.title or "") or _title_from(filename, "", blocks)
    return ParsedDocument(title[:200], blocks, None, [])


# ---------------------------------------------------------------- Markdown / text

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _parse_md(text: str, filename: str) -> ParsedDocument:
    blocks: list[Block] = []
    para: list[str] = []
    in_fence = False

    def flush() -> None:
        if para:
            blocks.append(Block("para", _clean("\n".join(para)), None))
            para.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            para.append(line)
            continue
        if in_fence:
            para.append(line)
            continue
        m = _MD_HEADING.match(line)
        if m:
            flush()
            blocks.append(Block("heading", _clean(m.group(2)), None, len(m.group(1))))
        elif not line.strip():
            flush()
        else:
            para.append(line)
    flush()
    return ParsedDocument(_title_from(filename, "", blocks), blocks, None, [])


def _parse_txt(text: str, filename: str) -> ParsedDocument:
    blocks: list[Block] = []
    for chunk in re.split(r"\n\s*\n", text):
        t = _clean(chunk.replace("\n", " "))
        if not t:
            continue
        m = _LEGAL.match(t)
        if m and len(t) <= 120:
            blocks.append(Block("heading", t, None, _LEGAL_LEVEL[m.group("kw").lower()]))
        elif len(t) <= 80 and t.isupper() and len(t.split()) >= 2:
            blocks.append(Block("heading", t.title(), None, 1))
        else:
            blocks.append(Block("para", t, None))
    return ParsedDocument(_title_from(filename, "", blocks), blocks, None, [])


def parse_document(kind: str, data: bytes, filename: str) -> ParsedDocument:
    if kind == "pdf":
        return _parse_pdf(data, filename)
    if kind == "docx":
        return _parse_docx(data, filename)
    text = data.decode("utf-8-sig")
    return _parse_md(text, filename) if kind == "md" else _parse_txt(text, filename)
