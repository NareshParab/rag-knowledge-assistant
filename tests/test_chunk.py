from __future__ import annotations

import itertools

from rag.ingest.chunk import approx_tokens, chunk_document
from rag.ingest.parse import Block, ParsedDocument


def doc(blocks):
    return ParsedDocument("Doc", blocks, 10, [])


def sentence(n: int, word: str = "word") -> str:
    return " ".join(f"{word}{i}" for i in range(n)) + "."


def test_chunks_follow_headings_and_keep_section_path():
    d = doc(
        [
            Block("heading", "Chapter I", 1, 1),
            Block("heading", "Article 1", 1, 3),
            Block("para", "Alpha beta gamma. " * 10, 1),
            Block("heading", "Article 2", 2, 3),
            Block("para", "Delta epsilon zeta. " * 10, 2),
            Block("heading", "Chapter II", 3, 1),
            Block("para", "Eta theta iota. " * 10, 3),
        ]
    )
    chunks = chunk_document(d)
    assert [c.section_path for c in chunks] == [
        "Chapter I > Article 1",
        "Chapter I > Article 2",
        "Chapter II",
    ]
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2), (3, 3)]
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_chunk_text_is_verbatim_source_text():
    paras = [sentence(40, f"p{i}x") for i in range(12)]
    d = doc([Block("heading", "H", 1, 1)] + [Block("para", p, 1) for p in paras])
    chunks = chunk_document(d, target_tokens=120, max_tokens=200, overlap_tokens=0)
    source = "\n\n".join(paras)
    for c in chunks:
        for piece in c.text.split("\n\n"):
            assert piece in source


def test_sizes_respect_target_and_max():
    paras = [sentence(60, f"q{i}x") for i in range(30)]
    d = doc([Block("para", p, 1) for p in paras])
    chunks = chunk_document(d, target_tokens=200, max_tokens=300, overlap_tokens=0)
    assert len(chunks) > 3
    assert all(c.token_count <= 300 for c in chunks)


def test_oversized_paragraph_is_split_on_sentences():
    long_para = " ".join(f"Sentence number {i} is here and has a few words." for i in range(120))
    chunks = chunk_document(doc([Block("para", long_para, 5)]), target_tokens=150, max_tokens=250)
    assert len(chunks) > 3
    assert all(c.token_count <= 250 for c in chunks)
    # no sentence is cut in half: every chunk starts with "Sentence number"
    assert all(c.text.startswith("Sentence number") for c in chunks)


def test_giant_unpunctuated_text_is_still_split():
    giant = " ".join(f"w{i}" for i in range(3000))
    chunks = chunk_document(doc([Block("para", giant, 1)]), target_tokens=150, max_tokens=250)
    assert len(chunks) > 3
    assert all(c.token_count <= 250 for c in chunks)


def test_overlap_repeats_the_last_sentence_within_a_section():
    paras = [
        f"Para {i} starts here. Body{i} "
        + sentence(70, f"z{i}x")
        + f" Closing remark {i} is short."
        for i in range(6)
    ]
    d = doc([Block("heading", "H", 1, 1)] + [Block("para", p, 1) for p in paras])
    chunks = chunk_document(d, target_tokens=130, max_tokens=250, overlap_tokens=30)
    assert len(chunks) >= 3
    for prev, nxt in itertools.pairwise(chunks):
        tail = prev.text.split(". ")[-1].strip().rstrip(".")
        assert tail.startswith("Closing remark")
        assert tail in nxt.text


def test_overlap_is_skipped_when_the_last_sentence_is_huge():
    paras = [f"Para {i} starts here. Body{i} " + sentence(70, f"y{i}x") for i in range(6)]
    d = doc([Block("para", p, 1) for p in paras])
    chunks = chunk_document(d, target_tokens=130, max_tokens=250, overlap_tokens=30)
    joined = [c.text for c in chunks]
    # each paragraph appears in exactly one chunk: nothing huge was duplicated
    for i in range(6):
        assert sum(f"y{i}x30 " in t for t in joined) == 1


def test_no_overlap_across_sections():
    d = doc(
        [
            Block("heading", "A", 1, 1),
            Block("para", sentence(80, "aa"), 1),
            Block("heading", "B", 1, 1),
            Block("para", sentence(80, "bb"), 1),
        ]
    )
    chunks = chunk_document(d, target_tokens=100, max_tokens=250, overlap_tokens=30)
    a_chunks = [c for c in chunks if c.section_path == "A"]
    b_chunks = [c for c in chunks if c.section_path == "B"]
    assert all("bb" not in c.text for c in a_chunks)
    assert all("aa" not in c.text for c in b_chunks)


def test_tiny_trailing_chunk_is_merged():
    d = doc(
        [
            Block("para", sentence(75, "m"), 1),
            Block("para", "Tiny tail.", 2),
        ]
    )
    chunks = chunk_document(d, target_tokens=100, max_tokens=300, overlap_tokens=0, min_tokens=40)
    assert len(chunks) == 1
    assert chunks[0].text.endswith("Tiny tail.")
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_page_range_spans_pages():
    d = doc([Block("para", sentence(50, "a"), 3), Block("para", sentence(50, "b"), 4)])
    (chunk,) = chunk_document(d, target_tokens=400)
    assert (chunk.page_start, chunk.page_end) == (3, 4)


def test_headings_without_body_produce_no_chunks():
    assert chunk_document(doc([Block("heading", "Only a heading", 1, 1)])) == []


def test_chunking_is_deterministic():
    paras = [sentence(50, f"d{i}x") for i in range(10)]
    d = doc([Block("para", p, 1) for p in paras])
    a = [c.text for c in chunk_document(d)]
    b = [c.text for c in chunk_document(d)]
    assert a == b


def test_approx_tokens():
    assert approx_tokens("") == 1
    assert approx_tokens("a" * 400) == 100
