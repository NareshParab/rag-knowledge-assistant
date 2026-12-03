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

MAX_RATE_LIMIT_RETRIES = 3
MAX_RATE_LIMIT_WAIT_S = 25.0
MAX_RETRY_AFTER_S = 30.0


class LLMError(Exception):
    """The model call failed. `status_code` is set when the provider answered with one."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ChatLLM(Protocol):
    model_id: str

    def complete(
        self, system: str, user: str, *, max_tokens: int = 200, temperature: float = 0.0
    ) -> str: ...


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
    ) -> None:
        self.model_id = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout
        self._client = client or httpx.Client()
        self._sleep = sleep

    def complete(
        self, system: str, user: str, *, max_tokens: int = 200, temperature: float = 0.0
    ) -> str:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        transient_retried = False
        rate_retries = 0
        waited = 0.0
        while True:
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
                raise LLMError("The model provider is rate limiting requests.", 429)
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
                )
            try:
                return str(resp.json()["choices"][0]["message"]["content"] or "")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("The model provider's reply was malformed.") from exc


class FakeLLM:
    """Scripted replies for tests. Records what it was asked."""

    model_id = "fake-llm"

    def __init__(self, replies: list[str | Exception]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(
        self, system: str, user: str, *, max_tokens: int = 200, temperature: float = 0.0
    ) -> str:
        self.calls.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
