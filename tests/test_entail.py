from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.answer import answer_question
from rag.config import Settings
from rag.entail import FakeEntailer, OnnxEntailer, check_claims, pitfall_restatement, premise_for
from rag.evaluation.answers import load_cases
from rag.evaluation.entailment import antonym, first_clause, negate, swap_numbers
from rag.llm import FakeLLM
from rag.rerank import FakeReranker
from rag.status import Status
from rag.verify import VerifiedClaim
from tests.test_answer import CORPUS, PENALTY_Q, PENALTY_QUOTE, env, good_for, reply  # noqa: F401

# ------------------------------------------------------------------ premises


def test_the_premise_is_the_quoted_sentence_plus_the_one_before():
    passage = "Scope 1 emissions are direct. Boilers count. Scope 2 is bought power. Grid power."
    assert premise_for(passage, "boilers count") == "Scope 1 emissions are direct. Boilers count."


def test_a_quote_fragment_is_judged_inside_its_sentence():
    passage = "Reports are due yearly. The operator pays a penalty of 250 euro for each week."
    assert "operator pays a penalty" in premise_for(passage, "penalty of 250 euro")


def test_an_unplaceable_quote_falls_back_to_the_passage_start():
    assert premise_for("One sentence only.", "text that is not there") == "One sentence only."


# ----------------------------------------------------------------- the check


def _claim(text, quote="x"):
    return VerifiedClaim(text, ["E1"], quote)


def test_a_flipped_negation_is_removed_but_a_faithful_claim_is_kept():
    ev = {"E1": "Scope 3 reporting is not required for small firms."}
    ok, bad = (
        _claim("Scope 3 reporting is not required for small firms."),
        _claim("Scope 3 reporting is required for small firms."),
    )
    kept, removed, detail = check_claims(
        FakeEntailer(), [ok, bad], ev, contradiction_max=0.5, entailment_min=0.3
    )
    assert kept == [ok] and removed == ["contradicted"]
    assert [d["verdict"] for d in detail] == ["ok", "contradicted"]
    assert all("text" not in d for d in detail)  # numbers only, never claim text


def test_a_claim_the_evidence_does_not_address_is_not_entailed():
    ev = {"E1": "The audit cycle is about every three years."}
    kept, removed, _ = check_claims(
        FakeEntailer(), [_claim("Credits sell for high prices on exchanges.")], ev,
        contradiction_max=0.5, entailment_min=0.3,
    )  # fmt: skip
    assert kept == [] and removed == ["not_entailed"]


class _FixedScores:
    """Always returns the same (contradiction, entailment, neutral) scores."""

    model_id = "fixed"

    def __init__(self, contradiction: float) -> None:
        self.c = contradiction

    def scores(self, premise: str, hypothesis: str):
        return (self.c, 0.02, 1 - self.c - 0.02)


def test_the_default_threshold_keeps_a_moderate_score_but_removes_a_strong_one():
    # real correct claims restating a negative scored 0.75-0.77 and were wrongly removed at 0.7
    limit = Settings(_env_file=None).entailment_contradiction_max
    claim = _claim("It is not sufficient to report only the location-based figure.")
    ev = {"E1": "Common errors: location-based Scope 2 only."}
    kept, _, _ = check_claims(
        _FixedScores(0.77), [claim], ev, contradiction_max=limit, entailment_min=0.0
    )
    assert kept == [claim]
    flip = _claim("Scope 3 reporting is not required for large firms.")
    kept, removed, _ = check_claims(
        _FixedScores(0.98),
        [flip],
        {"E1": "Scope 3 reporting is required for large firms."},
        contradiction_max=limit,
        entailment_min=0.0,
    )
    assert kept == [] and removed == ["contradicted"]


def test_a_negated_claim_on_a_pitfall_sentence_is_not_removed():
    # real case (batch 2, D116): scored 0.967 contradiction, yet the claim is correct
    premise = (
        "Ignoring monitoring costs and buffer deductions. "
        "Treating registration as the same thing as issuance."
    )
    claim = _claim("Registration is not the same as issuance of credits.")
    kept, removed, detail = check_claims(
        _FixedScores(0.97), [claim], {"E1": premise}, contradiction_max=0.85, entailment_min=0.0
    )
    assert kept == [claim] and removed == [] and detail[0]["pitfall_exempt"] is True


@pytest.mark.parametrize(
    ("premise", "claim"),
    [
        ("Scope 3 reporting is required for large firms.", "Scope 3 reporting is not required."),
        ("Calculating Scope 2 is required for all firms.", "Calculating Scope 2 is not required."),
        ("A common mistake is to omit refrigerants.", "Omitting refrigerants is not a mistake."),
        ("Common errors: missing refrigerants.", "Refrigerants are required for every firm."),
    ],
)
def test_the_pitfall_exemption_does_not_cover_real_flips(premise, claim):
    assert pitfall_restatement(premise, claim) is False
    kept, removed, _ = check_claims(
        _FixedScores(0.98), [_claim(claim)], {"E1": premise},
        contradiction_max=0.85, entailment_min=0.0,
    )  # fmt: skip
    assert kept == [] and removed == ["contradicted"]


# ------------------------------------------------------------ in the pipeline

FLIPPED = {
    "text": "A late filing does not cost a penalty of 250 euro for each week of delay.",
    "quote": PENALTY_QUOTE,
}


def ask_with(env, entailment, claim):  # noqa: F811
    conn, kb_id, embedder, settings = env
    s = settings.model_copy(update={"entailment": entailment})
    c = {**good_for(env), **claim}
    return answer_question(
        conn, kb_id, embedder, FakeReranker(), FakeLLM([reply([c])]), PENALTY_Q, s
    )


def test_the_verifier_alone_lets_a_meaning_flip_through(env):  # noqa: F811
    ans = ask_with(env, "off", FLIPPED)
    assert ans.status is Status.ANSWERED and ans.removed_claims == 0


def test_the_entailment_check_removes_it(env):  # noqa: F811
    ans = ask_with(env, "fake", FLIPPED)
    assert ans.claims == [] and ans.removed_claims == 1
    assert ans.trace["verification"]["removed"] == ["contradicted"]
    assert ans.trace["entailment"]["claims"][0]["verdict"] == "contradicted"
    assert ans.status is not Status.ANSWERED


def test_a_faithful_claim_still_passes_with_the_check_on(env):  # noqa: F811
    ans = ask_with(env, "fake", {})
    assert ans.status is Status.ANSWERED and len(ans.claims) == 1
    assert ans.trace["entailment"]["claims"][0]["verdict"] == "ok"


def test_the_check_is_skipped_when_nothing_survived_the_verifier(env):  # noqa: F811
    ans = ask_with(env, "fake", {"quote": "a quote that is not in the source at all"})
    assert "entailment" not in ans.trace


# ------------------------------------------------------- the mutation helpers


def test_mutations_change_the_meaning_but_keep_the_words():
    assert negate("The fee is due in May.") == "The fee is not due in May."
    assert negate("The fee is not due in May.") == "The fee is due in May."
    assert swap_numbers("Cut 20 to 30 percent.") == "Cut 30 to 20 percent."
    assert antonym("Costs increase in May.") == "Costs decrease in May."
    assert first_clause("Scope 1 means direct emissions, such as boilers") == (
        "Scope 1 means direct emissions"
    )
    assert swap_numbers("Only one number 5 here.") is None


# ---------------------------------------------------------- the question set

BATCH = Path(__file__).parent.parent / "eval" / "batches" / "batch_5_reasoning.jsonl"


def test_the_reasoning_question_set_is_well_formed():
    cases = load_cases(BATCH)
    assert len({c.id for c in cases}) == len(cases)
    kinds = {c.kind for c in cases}
    assert {"multi", "trap", "single"} <= kinds
    for c in cases:
        if c.kind == "multi":
            assert len(c.expected) >= 2, c.id  # the answer needs more than one passage
        if c.kind == "trap":
            assert c.must_include_any, c.id  # a trap question names what a right answer says
        if c.expected_status is Status.ANSWERED:
            assert c.expected, c.id


def test_the_expected_evidence_is_in_the_knowledge_document():
    docx = pytest.importorskip("docx")
    d = docx.Document(Path(__file__).parent.parent / "eval/corpus/ghg_esg_carbon_energy_brsr.docx")
    text = " ".join(p.text for p in d.paragraphs)

    def norm(s):
        return " ".join(s.replace("“", '"').replace("”", '"').split()).casefold()

    for line in BATCH.read_text(encoding="utf-8").splitlines():
        for e in json.loads(line).get("expected", []):
            assert norm(e) in norm(text), e[:60]


# ------------------------------------------------------------- the real model


@pytest.mark.slow
def test_the_real_model_tells_support_from_contradiction(model_cache):
    s = Settings(_env_file=None)
    m = OnnxEntailer(s.entailment_model, s.entailment_file, model_cache)
    src = "Reporting entities are not required to disclose Scope 3 under this rule."
    c_ok, e_ok, _ = m.scores(src, "Scope 3 disclosure is not mandatory under this rule.")
    c_bad, e_bad, _ = m.scores(src, "Reporting entities are required to disclose Scope 3.")
    assert e_ok > 0.8 and c_ok < 0.2
    assert c_bad > 0.8 and e_bad < 0.2
