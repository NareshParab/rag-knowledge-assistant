"""Structure-aware chunking.

A chunk never crosses a heading, keeps the path of headings above it, and records the pages it
spans. Chunk text is verbatim extracted text (never generated), which is what makes quote
verification possible later. Neighbouring chunks in one section share a small overlap so a
sentence at a boundary is findable from both sides.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rag.ingest.parse import ParsedDocument

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"])")


def approx_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token). Good enough for sizing chunks."""
    return max(1, (len(text) + 3) // 4)


@dataclass
class Chunk:
    ordinal: int
    text: str
    section_path: str
    page_start: int | None
    page_end: int | None
    token_count: int

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


@dataclass
class _Unit:
    text: str
    page: int | None

    @property
    def tokens(self) -> int:
        return approx_tokens(self.text)


def _split_sentences(text: str, limit_tokens: int) -> list[str]:
    """Split an oversized paragraph into pieces of at most `limit_tokens`, at sentence ends."""
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(text):
        # A single giant "sentence" (no punctuation) is split on words as a last resort.
        while approx_tokens(sent) > limit_tokens:
            words = sent.split(" ")
            take, size = [], 0
            for w in words:
                if size + len(w) + 1 > limit_tokens * 4 and take:
                    break
                take.append(w)
                size += len(w) + 1
            head = " ".join(take)
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(head)
            sent = " ".join(words[len(take) :])
            if not sent:
                break
        if not sent:
            continue
        if cur and approx_tokens(cur + " " + sent) > limit_tokens:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _tail_overlap(units: list[_Unit], overlap_tokens: int) -> _Unit | None:
    """The last sentence(s) of a chunk, to start the next chunk with."""
    if overlap_tokens <= 0 or not units:
        return None
    last = units[-1]
    sents = _SENTENCE.split(last.text)
    picked: list[str] = []
    total = 0
    for s in reversed(sents):
        t = approx_tokens(s)
        if picked and total + t > overlap_tokens:
            break
        picked.insert(0, s)
        total += t
        if total >= overlap_tokens:
            break
    text = " ".join(picked).strip()
    # Do not carry the whole paragraph (that would just duplicate the chunk), and do not let a
    # single huge sentence blow far past the overlap budget.
    if not text or (text == last.text.strip() and len(sents) == 1):
        return None
    if approx_tokens(text) > 2 * overlap_tokens:
        return None
    return _Unit(text, last.page)


def chunk_document(
    doc: ParsedDocument,
    *,
    target_tokens: int = 350,
    max_tokens: int = 450,
    overlap_tokens: int = 40,
    min_tokens: int = 60,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []  # (level, heading text)
    buf: list[_Unit] = []
    buf_section = ""

    def path() -> str:
        return " > ".join(t for _, t in stack)

    def emit(units: list[_Unit], section: str) -> None:
        text = "\n\n".join(u.text for u in units).strip()
        if not text:
            return
        pages = [u.page for u in units if u.page is not None]
        chunks.append(
            Chunk(
                ordinal=len(chunks),
                text=text,
                section_path=section,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                token_count=approx_tokens(text),
            )
        )

    def flush(carry: bool) -> list[_Unit]:
        nonlocal buf
        if not buf:
            return []
        emit(buf, buf_section)
        carried = _tail_overlap(buf, overlap_tokens) if carry else None
        buf = []
        return [carried] if carried else []

    for block in doc.blocks:
        if block.kind == "heading":
            flush(carry=False)
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
            continue

        pieces = (
            _split_sentences(block.text, target_tokens)
            if approx_tokens(block.text) > max_tokens
            else [block.text]
        )
        for piece in pieces:
            unit = _Unit(piece, block.page)
            if not buf:
                buf_section = path()
            buf_tokens = sum(u.tokens for u in buf)
            if buf and buf_tokens + unit.tokens > target_tokens:
                buf = flush(carry=True)
                if not buf:
                    buf_section = path()
            buf.append(unit)
    flush(carry=False)

    # Merge a tiny trailing chunk into its predecessor when they share a section.
    merged: list[Chunk] = []
    for c in chunks:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and c.token_count < min_tokens
            and c.section_path == prev.section_path
            and prev.token_count + c.token_count <= max_tokens
        ):
            prev.text = f"{prev.text}\n\n{c.text}"
            prev.token_count = approx_tokens(prev.text)
            ends = [p for p in (prev.page_end, c.page_end) if p is not None]
            prev.page_end = max(ends) if ends else None
        else:
            merged.append(c)
    for i, c in enumerate(merged):
        c.ordinal = i
    return merged
