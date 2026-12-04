"""The one place where an answer's status is decided. Pure, so it is easy to test and audit."""

from __future__ import annotations

from enum import StrEnum

from rag.guard import Route


class Status(StrEnum):
    ANSWERED = "ANSWERED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    NOT_FOUND = "NOT_FOUND"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    BLOCKED = "BLOCKED"
    SYSTEM_ERROR = "SYSTEM_ERROR"


def decide_status(
    *,
    route: Route,
    gate_passed: bool,
    generation_failed: bool,
    answerable: str | None,
    kept_claims: int,
    removed_claims: int,
) -> Status:
    """Order matters: refusals first, then failures, then evidence, then verification."""
    if route is Route.BLOCKED:
        return Status.BLOCKED
    if route is Route.OUT_OF_SCOPE:
        return Status.OUT_OF_SCOPE
    if not gate_passed:
        return Status.NOT_FOUND
    if generation_failed:
        return Status.SYSTEM_ERROR
    if answerable == "no" or kept_claims == 0:
        return Status.NOT_FOUND
    if answerable == "partial" or removed_claims > 0:
        return Status.PARTIALLY_SUPPORTED
    return Status.ANSWERED
