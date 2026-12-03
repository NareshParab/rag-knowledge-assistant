from __future__ import annotations

import httpx
import pytest

from rag.llm import FakeLLM, FallbackLLM, LLMError, OpenAICompatibleLLM
from rag.pacer import PacerWaitTooLongError, TokenPacer
from rag.ratelimit import SlidingWindowLimiter


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def pacer(limit, clock, max_wait=25.0):
    return TokenPacer(limit, max_wait_s=max_wait, clock=clock, sleep=clock.sleep)


def test_requests_within_budget_do_not_wait():
    c = Clock()
    p = pacer(8000, c)
    p.acquire(3000), p.acquire(3000)
    assert c.sleeps == [] and p.used() == 6000


def test_a_request_that_does_not_fit_waits_for_the_window():
    c = Clock()
    p = pacer(8000, c, max_wait=120)
    p.acquire(5000)
    c.now += 10
    p.acquire(5000)
    assert c.sleeps == [pytest.approx(50.0)] and p.used() == 5000


def test_waits_beyond_the_callers_patience_raise_without_waiting():
    c = Clock()
    p = pacer(8000, c)
    p.acquire(5000)
    with pytest.raises(PacerWaitTooLongError):
        p.acquire(5000)
    assert c.sleeps == [] and p.used() == 5000


def test_oversized_requests_are_clamped_and_usage_settles():
    c = Clock()
    p = pacer(8000, c)
    r = p.acquire(50_000)
    assert r.tokens == 8000
    p.settle(r, 2500)
    assert p.used() == 2500
    p.settle(r, None)
    assert p.used() == 2500
    with pytest.raises(ValueError, match="positive"):
        TokenPacer(0)


def llm_with(handler, pacer=None, extra=None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleLLM(
        "https://x.test/v1",
        "k",
        "m",
        client=client,
        sleep=lambda s: None,
        pacer=pacer,
        extra_payload=extra,
    )


def test_llm_reserves_before_sending_and_settles_to_reported_usage():
    c = Clock()
    p = pacer(8000, c)
    seen = {}

    def handler(req):
        seen["reserved"] = p.used()
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 120}}
        )

    assert llm_with(handler, p).complete("sys", "usr", max_tokens=500) == "ok"
    assert seen["reserved"] >= 500 and p.used() == 120


def test_llm_surfaces_a_spent_budget_as_429_without_calling_the_provider():
    c = Clock()
    p = pacer(1000, c, max_wait=1)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    m = llm_with(handler, p)
    m.complete("s", "u", max_tokens=900)  # reserves ~900 of the 1,000-token minute
    with pytest.raises(LLMError) as e:
        m.complete("s", "u", max_tokens=900)
    assert e.value.status_code == 429 and calls["n"] == 1


def test_json_mode_and_extra_payload_are_sent_only_when_asked():
    import json

    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    llm_with(handler).complete("s", "u")
    llm_with(handler, extra={"reasoning_effort": "low"}).complete("s", "u", json_mode=True)
    assert "response_format" not in bodies[0] and "reasoning_effort" not in bodies[0]
    assert (
        bodies[1]["response_format"] == {"type": "json_object"}
        and bodies[1]["reasoning_effort"] == "low"
    )


def test_fallback_is_used_for_rate_limits_and_outages_but_not_for_bad_requests():
    a, b = FakeLLM([LLMError("busy", 429)]), FakeLLM(["from b"])
    f = FallbackLLM(a, b)
    assert f.complete("s", "u") == "from b" and f.last_used == "fake-llm"
    down = FallbackLLM(FakeLLM([LLMError("down", 503)]), FakeLLM(["b"]))
    assert down.complete("s", "u") == "b"
    bad = FallbackLLM(FakeLLM([LLMError("bad request", 400)]), FakeLLM(["never"]))
    with pytest.raises(LLMError) as e:
        bad.complete("s", "u")
    assert e.value.status_code == 400
    both = FallbackLLM(FakeLLM([LLMError("x", 429)]), FakeLLM([LLMError("y", 503)]))
    with pytest.raises(LLMError):
        both.complete("s", "u")


def test_rate_limiter_window_and_keys():
    c = Clock()
    lim = SlidingWindowLimiter(2, 60, clock=c)
    assert lim.check("a") == (True, 0) and lim.check("a") == (True, 0)
    ok, retry = lim.check("a")
    assert ok is False and 1 <= retry <= 61
    assert lim.check("b") == (True, 0)  # another client is unaffected
    c.now += 61
    assert lim.check("a") == (True, 0)
    assert SlidingWindowLimiter(0).check("x") == (True, 0)  # 0 means unlimited
