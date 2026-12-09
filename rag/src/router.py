"""Классификатор и маршрутизатор текстовых запросов для RAGAgent."""

from __future__ import annotations

import re
import time
from typing import Any


_ADD_WORDS_PATTERNS = (
    r"добав[а-яё]*.*слов",
    r"обнов[а-яё]*.*(баз|словар)",
    r"пополн[а-яё]*.*(баз|словар)",
    r"вытащ[а-я]*\s+слов",
    r"извлек[а-я]*\s+лексик",
    r"refresh_vocabulary",
    r"add_words",
)

_FIND_TOPICS_PATTERNS = (
    r"какие\s+тем",
    r"список\s+тем",
    r"пришл[а-я]*\s+.*тем",
    r"определ[а-я]*\s+тем",
    r"найд[а-я]*\s+тем",
    r"тем[а-я]*\s+из\s+(пкм|замет|файл)",
    r"list_topics",
    r"find_topics",
)

_FIND_SENTENCE_PATTERNS = (
    r"предложен[а-я]*",
    r"фраз[а-я]*",
    r"пример\s+по\s+тем",
    r"цитат[а-я]*",
    r"find_sentence",
)


def classify_request(query: str) -> str:
    """Определяет тип запроса: add_words, find_topics или find_sentence."""
    text = (query or "").strip().lower()
    if any(re.search(p, text) for p in _ADD_WORDS_PATTERNS):
        return "add_words"
    if any(re.search(p, text) for p in _FIND_SENTENCE_PATTERNS):
        return "find_sentence"
    if any(re.search(p, text) for p in _FIND_TOPICS_PATTERNS):
        return "find_topics"
    return "find_sentence"


def _call_list_topics(agent: Any, limit: int) -> tuple[str, ...]:
    try:
        return tuple(agent.list_topics(limit=limit))
    except TypeError:
        return tuple(agent.list_topics())[:limit]


def handle_request(agent: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Маршрутизирует запрос к методам контракта RAGAgent и замеряет время."""
    query = str(request.get("query", ""))
    topic = str(request.get("topic") or query)
    limit = int(request.get("limit") or request.get("n") or 5)

    req_type = classify_request(query)
    t0 = time.perf_counter()

    if req_type == "add_words":
        update = agent.refresh_vocabulary()
        payload: Any = {"added_count": getattr(update, "added_count", 0)}
    elif req_type == "find_topics":
        topics = _call_list_topics(agent, limit=limit)
        payload = {"topics": list(topics)}
    else:
        match = agent.find_sentence(topic)
        payload = {
            "sentence": getattr(match, "text", None) if match else None,
            "source_path": getattr(match, "source_path", None) if match else None,
        }

    latency_sec = round(time.perf_counter() - t0, 4)
    return {
        "request_type": req_type,
        "result": payload,
        "latency_sec": latency_sec,
    }
