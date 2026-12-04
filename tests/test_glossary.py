from __future__ import annotations

import pytest

from rag import kb
from rag.errors import ConflictError
from rag.glossary import expand_query, mine_acronyms, validate_entries
from rag.ingest.pipeline import ingest_document


def test_mines_full_name_then_acronym():
    text = "The Harbour Review Board (HRB) decides appeals. Report to the Northern Coast Authority (NCA)."
    assert mine_acronyms([text]) == {
        "HRB": "Harbour Review Board",
        "NCA": "Northern Coast Authority",
    }


def test_skips_minor_words_in_the_acronym():
    text = "Business Responsibility and Sustainability Report (BRSR) is required."
    assert mine_acronyms([text]) == {"BRSR": "Business Responsibility and Sustainability Report"}


def test_mines_acronym_then_full_name():
    assert mine_acronyms(["Use CBAM (Carbon Border Adjustment Mechanism) for imports."]) == {
        "CBAM": "Carbon Border Adjustment Mechanism"
    }


def test_takes_only_the_words_that_form_the_acronym():
    text = "Every importer must report to the Bureau of Energy Efficiency (BEE) each year."
    assert mine_acronyms([text]) == {"BEE": "Bureau of Energy Efficiency"}


@pytest.mark.parametrize(
    "text",
    [
        "See the table (Schedule 2) for details.",
        "The fee (EUR) is paid.",  # initials do not match
        "Operators (see Article 5) must comply.",
        "This applies (HRB) to nobody in particular.",  # single word before the bracket
    ],
)
def test_ignores_parentheses_that_are_not_definitions(text):
    assert mine_acronyms([text]) == {}


def test_most_frequent_definition_wins():
    texts = ["Alpha Beta Gamma (ABG)."] * 2 + ["Another Brand Group (ABG)."]
    assert mine_acronyms(texts) == {"ABG": "Alpha Beta Gamma"}


def test_expand_adds_the_full_name_after_the_original_question():
    text, applied = expand_query("What does HRB do?", {"HRB": "Harbour Review Board"})
    assert text == "What does HRB do? Harbour Review Board"
    assert applied == [{"matched": "HRB", "added": "Harbour Review Board"}]


def test_expand_works_in_reverse_and_is_case_insensitive_for_long_acronyms():
    g = {"HRB": "Harbour Review Board", "BRSR": "Business Responsibility and Sustainability Report"}
    assert expand_query("what is brsr?", g)[0].endswith(
        "Business Responsibility and Sustainability Report"
    )
    assert expand_query("Who sits on the harbour review board?", g)[0].endswith("HRB")


def test_short_acronyms_do_not_match_ordinary_words():
    assert expand_query("is it allowed?", {"IT": "Information Technology"})[0] == "is it allowed?"
    assert expand_query("IT systems", {"IT": "Information Technology"})[0].endswith(
        "Information Technology"
    )


def test_no_duplicate_expansion_when_both_forms_are_present():
    q = "HRB means Harbour Review Board"
    assert expand_query(q, {"HRB": "Harbour Review Board"}) == (q, [])


def test_validate_entries():
    assert validate_entries({" BRSR ": " Business  Responsibility "}) == {
        "BRSR": "Business Responsibility"
    }
    for bad in ({"": "x long enough"}, {"a b": "meaning here"}, {"OK": "no"}, {"OK": "x" * 201}):
        with pytest.raises(ValueError):
            validate_entries(bad)
    with pytest.raises(ValueError, match="at most"):
        validate_entries({f"K{i}": "meaning here" for i in range(501)})


def test_glossary_follows_the_data_when_a_version_is_activated(conn, embedder, settings):
    kb_id = kb.create_kb(conn, "K", "", embedder)
    v1 = kb.target_version(conn, kb_id)
    ingest_document(
        conn,
        v1,
        "a.md",
        b"# A\n\nThe Harbour Review Board (HRB) decides appeals every year.",
        embedder,
        settings,
    )
    kb.refresh_auto_glossary(conn, kb_id)
    assert kb.get_glossary(conn, kb_id) == {"HRB": "Harbour Review Board"}

    v2 = kb.start_replacement(conn, kb_id, embedder)
    ingest_document(
        conn,
        v2,
        "b.md",
        b"# B\n\nThe Carbon Credit Trading Scheme (CCTS) starts next year for everyone.",
        embedder,
        settings,
    )
    kb.activate_version(conn, v2)
    assert kb.get_glossary(conn, kb_id) == {
        "CCTS": "Carbon Credit Trading Scheme"
    }  # old terms gone


def test_manual_entries_override_mined_ones_and_survive_refreshes(conn, embedder, settings):
    kb_id = kb.create_kb(conn, "K", "", embedder)
    v = kb.target_version(conn, kb_id)
    ingest_document(
        conn,
        v,
        "a.md",
        b"# A\n\nThe Harbour Review Board (HRB) decides appeals every year.",
        embedder,
        settings,
    )
    kb.set_manual_glossary(
        conn, kb_id, {"HRB": "Harbour Appeals Panel", "XYZ": "Something Extra Here"}
    )
    kb.refresh_auto_glossary(conn, kb_id)
    assert kb.get_glossary(conn, kb_id) == {
        "HRB": "Harbour Appeals Panel",
        "XYZ": "Something Extra Here",
    }
    assert kb.get_glossary_parts(conn, kb_id)["auto"] == {"HRB": "Harbour Review Board"}
    with pytest.raises(ConflictError):
        kb.set_manual_glossary(conn, kb_id, {"bad key": "x"})
