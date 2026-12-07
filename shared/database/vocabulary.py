"""Shared vocabulary storage interface for Tutor and RAG."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True)
class VocabularyEntry:
    russian: str
    english: str


class VocabularyStoreError(RuntimeError):
    """The storage operation failed and its changes were rolled back."""


class VocabularyStore(Protocol):
    def add_entries(self, entries: Sequence[VocabularyEntry]) -> int:
        """Atomically insert missing pairs and return the number inserted.

        Strip surrounding whitespace. Raise ValueError if either field of
        any entry is blank. Duplicates preserve their review history.
        """
        ...

    def take_due(self, *, today: date, limit: int = 5) -> tuple[VocabularyEntry, ...]:
        """Return up to limit due entries and record their reviews atomically.

        Include new and overdue entries. Return an empty tuple when none
        are due. Raise ValueError if limit is less than one.
        """
        ...
