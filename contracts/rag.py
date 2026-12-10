"""Single text-in, JSON-out interface for the RAG agent."""

from typing import Protocol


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
