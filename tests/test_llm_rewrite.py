from __future__ import annotations

import json

import httpx
import pytest

from rag.llm import FakeLLM, LLMError, OpenAICompatibleLLM
from rag.rewrite import MAX_OUTPUT_CHARS, Turn, condense_question

OK = {"choices": [{"message": {"content": "hello"}}]}


def make(handler, sleeps=None):
    sleeps = sleeps if sleeps is not None else []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleLLM(
        "https://api.example.test/v1/", "secret", "m1", client=client, sleep=sleeps.append
    )


def test_request_shape_and_auth():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = (
            str(req.url),
            req.headers["authorization"],
            json.loads(req.content),
        )
        return httpx.Response(200, json=OK)

    assert make(handler).complete("sys", "usr", max_tokens=50) == "hello"
    assert seen["url"] == "https://api.example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert seen["body"]["max_tokens"] == 50 and seen["body"]["model"] == "m1"


def test_rate_limit_is_waited_out_using_retry_after():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(req):
        calls["n"] += 1
        return (
            httpx.Response(429, headers={"Retry-After": "4"})
            if calls["n"] < 3
            else httpx.Response(200, json=OK)
        )

    assert make(handler, sleeps).complete("s", "u") == "hello"
    assert sleeps == [4.0, 4.0]


def test_total_rate_limit_wait_is_bounded():
    sleeps: list[float] = []

    def handler(req):
        return httpx.Response(429, headers={"Retry-After": "12"})

    with pytest.raises(LLMError) as err:
        make(handler, sleeps).complete("s", "u")
    assert err.value.status_code == 429 and sum(sleeps) <= 25.0


def test_server_errors_retry_once_and_client_errors_not_at_all():
    n = {"n": 0}

    def flaky(req):
        n["n"] += 1
        return httpx.Response(503)

    with pytest.raises(LLMError):
        make(flaky).complete("s", "u")
    assert n["n"] == 2

    n["n"] = 0

    def bad(req):
        n["n"] += 1
        return httpx.Response(401)

    with pytest.raises(LLMError) as err:
        make(bad).complete("s", "u")
    assert n["n"] == 1 and err.value.status_code == 401


def test_errors_never_contain_the_prompt():
    def handler(req):
        return httpx.Response(400, text="echo: the secret prompt")

    with pytest.raises(LLMError) as err:
        make(handler).complete("s", "the secret prompt")
    assert "secret prompt" not in str(err.value)


def test_error_reason_names_the_limit_but_never_the_content():
    body = {
        "error": {
            "type": "tokens",
            "code": "rate_limit_exceeded",
            "message": "Rate limit reached on tokens per day (TPD): the secret prompt",
        }
    }

    def handler(req):
        return httpx.Response(429, json=body, headers={"Retry-After": "900"})

    with pytest.raises(LLMError) as err:
        make(handler).complete("s", "the secret prompt")
    assert "per day" in err.value.reason and "rate_limit_exceeded" in err.value.reason
    assert "secret prompt" not in err.value.reason and "secret prompt" not in str(err.value)

    def bad(req):
        return httpx.Response(400, json={"error": {"code": "json_validate_failed"}})

    with pytest.raises(LLMError) as err:
        make(bad).complete("s", "u")
    assert err.value.status_code == 400 and err.value.reason == "json_validate_failed"


def test_malformed_reply_is_an_llm_error():
    with pytest.raises(LLMError, match="malformed"):
        make(lambda req: httpx.Response(200, json={"nope": 1})).complete("s", "u")


# ----------------------------------------------------------------- condensing

H = [
    Turn("user", "What reports do importers file?"),
    Turn("assistant", "An annual emissions report."),
]


def test_no_history_means_no_model_call():
    llm = FakeLLM([])
    q, info = condense_question(llm, [], "Who checks them?")
    assert q == "Who checks them?" and info["used"] is False and llm.calls == []


def test_no_llm_falls_back_to_the_original_question():
    q, info = condense_question(None, H, "Who checks them?")
    assert q == "Who checks them?" and "no language model" in info["reason"]


def test_rewrites_a_follow_up_and_cleans_the_output():
    llm = FakeLLM(['Standalone question: "Who checks the emissions reports?"'])
    q, info = condense_question(llm, H, "Who checks them?")
    assert q == "Who checks the emissions reports?"
    assert info == {"used": True, "reason": "rewritten", "changed": True}
    system, user = llm.calls[0]
    assert "Do NOT answer" in system
    assert "<conversation>" in user and "User: What reports do importers file?" in user


@pytest.mark.parametrize("bad", ["", "two\nlines", "x" * (MAX_OUTPUT_CHARS + 1)])
def test_unusable_output_falls_back(bad):
    q, info = condense_question(FakeLLM([bad]), H, "Who checks them?")
    assert q == "Who checks them?" and info["reason"] == "unusable output"


def test_model_errors_fall_back_without_raising():
    q, info = condense_question(FakeLLM([LLMError("down", 503)]), H, "Who checks them?")
    assert q == "Who checks them?" and info["reason"] == "model error" and info["status"] == 503


def test_history_is_trimmed_and_marked_as_data():
    llm = FakeLLM(["ok question?"])
    long_history = [Turn("user", f"turn {i} " + "y" * 2000) for i in range(20)]
    condense_question(llm, long_history, "next?")
    user = llm.calls[0][1]
    assert user.count("User:") == 6 and "turn 19" in user and "turn 5" not in user
    assert max(len(line) for line in user.splitlines()) < 700
