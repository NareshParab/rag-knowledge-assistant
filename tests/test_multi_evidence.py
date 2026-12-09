from __future__ import annotations

import pytest

from rag.answer import SYSTEM_PROMPT, _cache_key, evidence_plan, looks_multi_part
from rag.config import Settings


@pytest.mark.parametrize(
    "q",
    [
        "Which standards are used for GHG inventories, and which one is mandatory in India?",
        "How does the PAT scheme relate to the Carbon Credit Trading Scheme?",
        "What is the difference between intensity and SEC?",
        "Compare Scope 1 and Scope 2.",
        "What does the pack say about assurance for ESG reports and for BRSR Core?",
    ],
)
def test_questions_that_ask_about_several_things_are_recognised(q):
    assert looks_multi_part(q)


@pytest.mark.parametrize(
    "q",
    [
        "What does Scope 1 cover?",
        "Which seven gases are in the Kyoto basket?",
        "How often is the audit repeated?",
        "Is BRSR mandatory for every listed company?",
        "What is a handbook, in brief?",  # "handbook" contains "and" but is not the word
    ],
)
def test_single_topic_questions_are_not(q):
    assert not looks_multi_part(q)


def test_a_multi_part_question_gets_a_wider_evidence_block():
    s = Settings(_env_file=None)
    top_k, items, budget, wide = evidence_plan(s, "What do audits and BRSR have in common?")
    assert wide and top_k > s.answer_top_k and items > s.answer_max_evidence
    assert budget > s.answer_evidence_tokens


def test_an_ordinary_question_keeps_the_normal_plan():
    s = Settings(_env_file=None)
    assert evidence_plan(s, "What does Scope 1 cover?") == (
        s.answer_top_k, s.answer_max_evidence, s.answer_evidence_tokens, False,
    )  # fmt: skip


def test_the_wide_plan_can_be_switched_off():
    s = Settings(answer_wide_evidence=False, _env_file=None)
    assert not evidence_plan(s, "Compare Scope 1 and Scope 2.")[3]


def test_the_wider_settings_are_part_of_the_cache_key():
    a = Settings(_env_file=None)
    b = Settings(answer_wide_max_evidence=3, _env_file=None)
    assert _cache_key(a, None, 1, "q", True) != _cache_key(b, None, 1, "q", True)


def test_the_prompt_asks_for_one_claim_per_evidence_item():
    assert "separate claim for each" in SYSTEM_PROMPT and "cite every item" in SYSTEM_PROMPT
