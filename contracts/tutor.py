"""Interface used by the application to talk to a chat's tutor."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Turn:
    text: str
    action: str
    mistakes: tuple[dict[str, str], ...] = ()
    added: int = 0


class TutorAgent(Protocol):
    def reply(self, message: str, *, daily_limit: int | None = None) -> Turn:
        """Reply to a user message and advance the current chat."""
        ...
