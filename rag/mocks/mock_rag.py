"""Мок RAGAgent для изолированных тестов и оценки без вызовов API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from rag.src.router import classify_request, handle_request
from shared.database import VocabularyEntry


@dataclass(frozen=True)
class MockSentenceMatch:
    text: str
    source_path: str


@dataclass(frozen=True)
class MockVocabularyUpdate:
    added_count: int


class MockRAGAgent:
    """Заглушка, реализующая контракт RAG для тестов и разработки."""

    def __init__(self, store=None, directories: Iterable[str] | None = None) -> None:
        self.store = store
        self.directories = list(directories or [])
        self._topics = ("Программирование", "Нейробиология", "Готовка")
        self._sentences = {
            "программирование": MockSentenceMatch(
                text="Я изучаю язык C и Python, и работа с указателями требует внимания.",
                source_path="mock://programming.md",
            ),
            "нейробиология": MockSentenceMatch(
                text="Качественный сон помогает мозгу закреплять новые знания и воспоминания.",
                source_path="mock://neurobiology.md",
            ),
            "готовка": MockSentenceMatch(
                text="Свежие специи полностью меняют вкус даже самого простого блюда.",
                source_path="mock://cooking.md",
            ),
        }

    def list_topics(self, limit: int = 5) -> tuple[str, ...]:
        return self._topics[:limit]

    def find_sentence(self, topic: str) -> MockSentenceMatch | None:
        key = topic.strip().lower()
        for name, match in self._sentences.items():
            if name in key or key in name:
                return match
        return self._sentences["программирование"]

    def refresh_vocabulary(self) -> MockVocabularyUpdate:
        entries = [
            VocabularyEntry(russian="указатель", english="pointer"),
            VocabularyEntry(russian="отладка", english="debugging"),
            VocabularyEntry(russian="память", english="memory"),
            VocabularyEntry(russian="специи", english="spices"),
        ]
        if self.store is not None:
            added = self.store.add_entries(entries)
        else:
            added = len(entries)
        return MockVocabularyUpdate(added_count=int(added))

    @staticmethod
    def classify_request(query: str) -> str:
        return classify_request(query)

    def handle_request(self, request: dict) -> dict:
        return handle_request(self, request)
