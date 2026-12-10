"""Single text-in, JSON-out interface for the RAG agent."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SentenceMatch:
    """A verbatim sentence and its source."""

    text: str
    source_path: str


@dataclass(frozen=True)
class VocabularyUpdate:
    """Number of new entries committed to the shared vocabulary."""

    added_count: int


class RagError(RuntimeError):
    """The RAG request failed or returned an invalid response."""


class RagAgent(Protocol):
    def request(self, message: str) -> str:
        """Handle an English request and return a JSON object as text.

        Successful responses use the status "ok" and include "topics",
        "sentence" and "source_path", or "added_count", depending on the
        operation. Empty results use the status "no_pkm" or "not_found".
        A failed operation uses the status "error" and an English "error"
        description.
        """
        ...
