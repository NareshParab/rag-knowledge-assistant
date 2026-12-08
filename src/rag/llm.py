"""A small client for OpenAI-compatible chat APIs (Groq, Gemini's compatible endpoint, Ollama).

Free tiers rate-limit by tokens per minute, so a 429 is waited out using the provider's
Retry-After (bounded), and a person is never left waiting indefinitely. Errors never carry the
prompt or the reply, so content cannot leak into logs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import httpx

from rag.pacer import PacerWaitTooLongError, TokenPacer

MAX_RATE_LIMIT_RETRIES = 3
MAX_RATE_LIMIT_WAIT_S = 25.0
MAX_RETRY_AFTER_S = 30.0


class LLMError(Exception):
    """The model call failed. `status_code` is set when the provider answered with one."""

    def __init__(self, message: str, status_code: int | None = None, reason: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason  # provider's error code, never the request or reply text


class ChatLLM(Protocol):
    model_id: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str: ...


def _provider_reason(resp: httpx.Response) -> str:
    """The provider's error code and, for a 429, which limit was hit. No request content."""
    try:
        err = resp.json().get("error") or {}
    except (ValueError, AttributeError):
        return ""
    if not isinstance(err, dict):
        return ""
    parts = [str(err.get(k))[:60] for k in ("type", "code") if err.get(k)]
    msg = str(err.get("message") or "")
    if resp.status_code == 429:
        for key in (
            "per day",
            "per minute",
            "per hour",
            "per second",
            "(TPD)",
            "(TPM)",
            "(RPD)",
            "(RPM)",
        ):
            if key in msg:
                parts.append(key)
    if resp.headers.get("Retry-After"):
        parts.append(f"retry-after {resp.headers['Retry-After'][:10]}s")
    return " ".join(parts)


def _retry_after(headers: httpx.Headers) -> float:
    try:
        return max(0.0, min(float(headers.get("Retry-After", "")), MAX_RETRY_AFTER_S))
    except ValueError:
        return 1.0


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        pacer: TokenPacer | None = None,
        extra_payload: dict | None = None,
    ) -> None:
        self.model_id = model
        self._pacer = pacer
        self._extra = dict(extra_payload or {})
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout
        self._client = client or httpx.Client()
        self._sleep = sleep

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        payload: dict = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self._extra,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        estimate = (len(system) + len(user)) // 3 + 1 + max_tokens

        transient_retried = False
        rate_retries = 0
        waited = 0.0
        while True:
            reservation = None
            if self._pacer is not None:
                try:
                    reservation = self._pacer.acquire(estimate)
                except PacerWaitTooLongError as exc:
                    raise LLMError("The model provider is rate limiting requests.", 429) from exc
            try:
                resp = self._client.post(
                    self._url, json=payload, headers=self._headers, timeout=self._timeout
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if not transient_retried:
                    transient_retried = True
                    self._sleep(1.0)
                    continue
                raise LLMError("The model provider could not be reached.") from exc

            if resp.status_code == 429:
                wait = _retry_after(resp.headers)
                if rate_retries < MAX_RATE_LIMIT_RETRIES and waited + wait <= MAX_RATE_LIMIT_WAIT_S:
                    rate_retries += 1
                    waited += wait
                    self._sleep(wait)
                    continue
                raise LLMError(
                    "The model provider is rate limiting requests.", 429, _provider_reason(resp)
                )
            if resp.status_code >= 500:
                if not transient_retried:
                    transient_retried = True
                    self._sleep(1.0)
                    continue
                raise LLMError(f"The model provider failed ({resp.status_code}).", resp.status_code)
            if resp.status_code >= 400:
                raise LLMError(
                    f"The model provider rejected the request ({resp.status_code}).",
                    resp.status_code,
                    _provider_reason(resp),
                )
            try:
                body = resp.json()
                text = str(body["choices"][0]["message"]["content"] or "")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("The model provider's reply was malformed.") from exc
            if self._pacer is not None and reservation is not None:
                usage = body.get("usage") or {}
                self._pacer.settle(reservation, usage.get("total_tokens"))
            return text


class FallbackLLM:
    """Try a primary model, and fall back to a secondary one when it is rate-limited or down."""

    def __init__(self, primary: ChatLLM, secondary: ChatLLM) -> None:
        self.model_id = primary.model_id
        self._models = (primary, secondary)
        self.last_used = primary.model_id

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        error: LLMError | None = None
        for model in self._models:
            try:
                out = model.complete(
                    system,
                    user,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                )
                self.last_used = model.model_id
                return out
            except LLMError as exc:
                error = exc
                if exc.status_code is not None and exc.status_code < 500 and exc.status_code != 429:
                    raise  # a 4xx other than 429: the request is wrong, another model won't help
        raise error or LLMError("No model is available.")


class FakeLLM:
    """Scripted replies for tests. Records what it was asked."""

    model_id = "fake-llm"

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        self.calls.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
