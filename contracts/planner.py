"""Interface used by the tutor to schedule lessons in Yandex Calendar."""

from typing import Protocol


class PlannerAgent(Protocol):
    def request(self, message: str) -> str:
        """Handle an English request and return a JSON object as text.

        To find a slot, search the next seven calendar days starting tomorrow
        in the calendar's time zone. Respect the daily time range and any
        minimum duration in the request. Return status "ok" with "start" and
        "end" as ISO 8601 date-times with UTC offsets for the earliest slot.

        To schedule an English lesson, use the date and start time agreed
        with the user. Return status "ok" after creating the calendar event.

        Unsuccessful responses use status "calendar_not_linked",
        "no_free_slot", or "error", with an English "error" description.
        The tutor relays the result to the user.
        """
        ...
