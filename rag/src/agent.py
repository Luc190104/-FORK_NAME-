"""Реализация RAG-агента по контракту shared.contracts.rag.RagAgent."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from shared.contracts.rag import RagError, SentenceMatch, VocabularyUpdate
from shared.database.vocabulary import VocabularyEntry, VocabularyStore, VocabularyStoreError

from rag.src.gigachat import GigaChatClient


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str: ...


class DirectoryGuard:
    """Ограничивает чтение заметок только явно разрешёнными директориями."""

    def __init__(self, allowed_directories: Iterable[str | Path] = ()) -> None:
        self.roots: tuple[Path, ...] = ()
        self.set_directories(allowed_directories)

    def set_directories(self, allowed_directories: Iterable[str | Path]) -> None:
        resolved: list[Path] = []
        for raw_dir in allowed_directories:
            path = Path(raw_dir).expanduser().resolve()
            if path.exists() and path.is_dir():
                resolved.append(path)
        self.roots = tuple(resolved)

    def is_allowed(self, candidate: Path) -> bool:
        target = candidate.expanduser().resolve()
        for root in self.roots:
            try:
                target.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def collect_documents(self) -> list[Path]:
        docs: list[Path] = []
        for root in self.roots:
            for item in sorted(root.rglob("*")):
                if item.is_file() and item.suffix.lower() in {".md", ".txt"} and self.is_allowed(item):
                    docs.append(item)
        return docs


class RAGAgent:
    """RAG-агент для поиска тем, предложений и пополнения словаря из ПКМ."""

    def __init__(
        self,
        store: VocabularyStore,
        llm_client: ChatModel | None = None,
        directories: Iterable[str | Path] = (),
        chunk_char_limit: int = 2500,
    ) -> None:
        self.store = store
        self.llm: ChatModel = llm_client or GigaChatClient()
        self.chunk_char_limit = max(500, int(chunk_char_limit))
        self.guard = DirectoryGuard()
        self._directories: tuple[Path, ...] = ()
        self.directories = directories

    @property
    def directories(self) -> tuple[Path, ...]:
        return self._directories

    @directories.setter
    def directories(self, paths: Iterable[str | Path]) -> None:
        self._directories = tuple(Path(p).expanduser().resolve() for p in paths)
        self.guard.set_directories(self._directories)

    def list_topics(self, limit: int = 5) -> tuple[str, ...]:
        """Возвращает до limit уникальных тем на русском языке."""
        if limit < 1:
            raise ValueError("limit must be at least one")
        try:
            topics: list[str] = []
            for doc_path in self.guard.collect_documents():
                raw = doc_path.read_text(encoding="utf-8", errors="ignore")
                headings = re.findall(r"^#+\s+([^\n]+?)(?:\s+—|\s*$)", raw, flags=re.MULTILINE)
                if headings:
                    for heading in headings:
                        clean = heading.strip()
                        if clean and clean not in topics:
                            topics.append(clean)
                            if len(topics) >= limit:
                                return tuple(topics)
                else:
                    stem = doc_path.stem.replace("_", " ").replace("-", " ").strip()
                    if stem and stem not in topics:
                        topics.append(stem)
                        if len(topics) >= limit:
                            return tuple(topics)
            return tuple(topics[:limit])
        except Exception as err:
            raise RagError(f"Не удалось получить список тем: {err}") from err

    def find_sentence(self, topic: str) -> SentenceMatch | None:
        """Возвращает дословное русское предложение по теме и путь к файлу, либо None."""
        if not topic or not topic.strip():
            raise ValueError("topic must not be blank")
        try:
            stop_words = {
                "найди", "найти", "предложение", "предложения", "на", "русском",
                "по", "теме", "тему", "темы", "про", "из", "в", "во", "к", "для", "с", "со",
            }
            raw_tokens = re.findall(r"[а-яёa-z0-9_]+", topic, flags=re.IGNORECASE)
            keywords: list[str] = []
            for word in raw_tokens:
                low_w = word.lower()
                if len(low_w) > 2 and low_w not in stop_words:
                    keywords.append(low_w)
                    if len(low_w) >= 6:
                        keywords.append(low_w[:5])

            for doc_path in self.guard.collect_documents():
                raw = doc_path.read_text(encoding="utf-8", errors="ignore")
                file_matches = any(
                    kw in raw.lower() or kw in doc_path.stem.lower() for kw in keywords
                )
                cleaned_doc = re.sub(r"^#+\s*[^\n]*", "", raw, flags=re.MULTILINE)

                for raw_part in re.split(r"(?<=[.!?])\s+|\n+", cleaned_doc):
                    sentence = " ".join(raw_part.strip(" -*`#—").split())
                    if len(sentence) < 8:
                        continue
                    low_s = sentence.lower()
                    if (keywords and any(kw in low_s for kw in keywords)) or file_matches:
                        return SentenceMatch(text=sentence, source_path=str(doc_path))
            return None
        except Exception as err:
            raise RagError(f"Не удалось найти предложение по теме '{topic}': {err}") from err

    def _iter_text_chunks(self) -> Iterable[str]:
        """Читает все разрешённые файлы ПКМ и режет текст на чанки для LLM."""
        for doc_path in self.guard.collect_documents():
            text = doc_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            for i in range(0, len(text), self.chunk_char_limit):
                chunk = text[i : i + self.chunk_char_limit].strip()
                if chunk:
                    yield chunk

    @staticmethod
    def _parse_entries(raw_content: str) -> list[VocabularyEntry]:
        cleaned = raw_content.replace("```json", "").replace("```", "").strip()
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            return []

        entries: list[VocabularyEntry] = []
        for row in parsed:
            if isinstance(row, dict):
                ru = str(row.get("russian", "")).strip()
                en = str(row.get("english", "")).strip()
                if ru and en:
                    entries.append(VocabularyEntry(russian=ru, english=en))
        return entries

    def refresh_vocabulary(self) -> VocabularyUpdate:
        """Сканирует все заметки ПКМ, переводит лексику и одной транзакцией пополняет словарь."""
        try:
            all_entries: list[VocabularyEntry] = []
            seen: set[tuple[str, str]] = set()

            for chunk in self._iter_text_chunks():
                prompt = (
                    "Извлеки из русскоязычной заметки полезные слова и короткие выражения для изучения "
                    "английского языка и подбери к ним точный контекстный перевод на английский.\n"
                    "Верни ответ СТРОГО в виде валидного JSON-массива без пояснений:\n"
                    '[{"russian": "слово или выражение", "english": "translation"}]'
                )
                raw_reply = self.llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Ты лексический модуль RAG для изучения письменного английского. "
                                "Возвращай строго JSON-массив пар russian/english."
                            ),
                        },
                        {"role": "user", "content": f"{prompt}\n\nЗаметка:\n{chunk}"},
                    ],
                    temperature=0.2,
                )
                for entry in self._parse_entries(raw_reply):
                    key = (entry.russian, entry.english)
                    if key not in seen:
                        seen.add(key)
                        all_entries.append(entry)

            if not all_entries:
                return VocabularyUpdate(added_count=0)

            added_count = self.store.add_entries(all_entries)
            return VocabularyUpdate(added_count=added_count)
        except (VocabularyStoreError, ValueError, json.JSONDecodeError, Exception) as err:
            raise RagError(f"Не удалось обновить словарь из заметок: {err}") from err


# --- Подключение маршрутизатора запросов по ТЗ ---
from rag.src.router import classify_request as _classify_request, handle_request as _handle_request
RAGAgent.classify_request = staticmethod(_classify_request)
RAGAgent.handle_request = _handle_request


# --- Защита _parse_entries от синтаксических ошибок в JSON от LLM ---
import inspect as _inspect_mod
import json as _json_mod
import re as _re_mod

_orig_parse_entries = RAGAgent._parse_entries
_orig_takes_self = len(_inspect_mod.signature(_orig_parse_entries).parameters) >= 2


def _call_orig_parse(self_obj, text):
    if _orig_takes_self:
        return _orig_parse_entries(self_obj, text)
    return _orig_parse_entries(text)


def _resilient_parse_entries(self, raw_reply):
    try:
        return _call_orig_parse(self, raw_reply)
    except Exception:
        text = raw_reply or ""
        pairs = [
            {"russian": m.group(1).strip(), "english": m.group(2).strip()}
            for m in _re_mod.finditer(
                r'"russian"\s*:\s*"([^"\\]+)"\s*,\s*"english"\s*:\s*"([^"\\]+)"',
                text,
                flags=_re_mod.IGNORECASE,
            )
        ]
        if not pairs:
            pairs = [
                {"russian": m.group(2).strip(), "english": m.group(1).strip()}
                for m in _re_mod.finditer(
                    r'"english"\s*:\s*"([^"\\]+)"\s*,\s*"russian"\s*:\s*"([^"\\]+)"',
                    text,
                    flags=_re_mod.IGNORECASE,
                )
            ]
        if not pairs:
            return []
        for candidate in (pairs, {"entries": pairs}, {"words": pairs}, {"vocabulary": pairs}):
            try:
                return _call_orig_parse(self, _json_mod.dumps(candidate, ensure_ascii=False))
            except Exception:
                continue
        return []


RAGAgent._parse_entries = _resilient_parse_entries
