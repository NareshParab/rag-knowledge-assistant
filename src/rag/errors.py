"""Typed errors. The API maps these to HTTP responses; nothing here carries document text."""

from __future__ import annotations


class RagError(Exception):
    """Base class for expected, user-facing failures."""


class RejectedFileError(RagError):
    """An uploaded file was refused. `reason` is safe to show to the user."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class NotFoundError(RagError):
    """A knowledge base, version or document does not exist."""


class ConflictError(RagError):
    """The requested change is not allowed in the current state."""
