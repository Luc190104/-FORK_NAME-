"""In-process interface between the tutor and the RAG agent."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SentenceMatch:
    """A verbatim sentence from a Markdown note and its source."""

    text: str
    source_path: str


@dataclass(frozen=True)
class VocabularyUpdate:
    """Number of new entries committed to the shared vocabulary."""

    added_count: int


class RagError(RuntimeError):
    """The RAG agent could not complete an operation."""


class RagAgent(Protocol):
    """RAG operations over the configured PKM directories.

    Each operation raises RagError if processing fails. Empty results are
    normal return values.
    """

    def list_topics(self, limit: int = 5) -> tuple[str, ...]:
        """Return up to limit distinct topics in Russian, or an empty tuple.

        Raise ValueError if limit is less than one.
        """
        ...

    def find_sentence(self, topic: str) -> SentenceMatch | None:
        """Return a matching Russian sentence verbatim, or None.

        Raise ValueError if topic is blank.
        """
        ...

    def refresh_vocabulary(self) -> VocabularyUpdate:
        """Add missing entries with context-appropriate English translations.

        Commit the new entries together. Return a count of zero when there
        are no new entries. Leave the vocabulary unchanged on failure.
        """
        ...
