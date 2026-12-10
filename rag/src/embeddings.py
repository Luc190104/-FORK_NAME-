"""Клиент локальной Giga-Embeddings и индекс предложений в памяти процесса."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from shared.contracts.rag import SentenceMatch


class LocalEmbeddings:
    model = "Giga-Embeddings-instruct-480M-0826 Q8_0"
    dimensions = 1024

    def __init__(self, port: int | None = None) -> None:
        port = port if port is not None else int(os.getenv("RAG_EMBEDDINGS_PORT", "18081"))
        self.url = f"http://127.0.0.1:{port}/v1/embeddings"
        self.opener = build_opener(ProxyHandler({}))

    def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
        body = json.dumps({"model": "giga-480m-q8", "input": texts}).encode()
        request = Request(self.url, body, {"Content-Type": "application/json"})
        with self.opener.open(request, timeout=60) as response:
            rows = sorted(json.load(response)["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Локальная модель вернула неверные индексы эмбеддингов.")
        vectors = []
        for row in rows:
            vector = tuple(float(value) for value in row["embedding"])
            length = math.hypot(*vector)
            if len(vector) != self.dimensions or not math.isfinite(length) or length == 0:
                raise ValueError("Локальная модель вернула некорректный эмбеддинг.")
            vectors.append(tuple(value / length for value in vector))
        return vectors


@dataclass(frozen=True)
class SearchHit:
    match: SentenceMatch
    score: float


class SentenceIndex:
    def __init__(self, embeddings: LocalEmbeddings) -> None:
        self.embeddings = embeddings
        self._signature: tuple = ()
        self._entries: list[tuple[SentenceMatch, tuple[float, ...]]] = []

    def update(self, paths: list[Path]) -> None:
        signature = []
        for path in paths:
            stat = path.stat()
            signature.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        signature = tuple(signature)
        if signature == self._signature:
            return

        matches = []
        for path in paths:
            text = path.read_text(encoding="utf-8-sig")
            text = re.sub(r"^\s*```[^\n]*\n.*?^\s*```[^\S\n]*$", "", text, flags=re.M | re.S)
            text = re.sub(r"^\s*#+\s+[^\n]*", "", text, flags=re.M)
            for part in re.split(r"(?<=[.!?])\s+|\n+", text):
                sentence = part.strip()
                if 8 <= len(sentence) <= 750 and re.search("[а-яё]{2}", sentence, re.I):
                    matches.append(SentenceMatch(text=sentence, source_path=str(path)))

        entries = []
        for start in range(0, len(matches), 8):
            batch = matches[start : start + 8]
            vectors = self.embeddings.embed([match.text for match in batch])
            entries.extend(zip(batch, vectors, strict=True))
        self._entries = entries
        self._signature = signature

    def search(self, topic: str) -> list[SearchHit]:
        if not self._entries:
            return []
        query = "Instruct: Retrieve a Russian sentence relevant to the user's topic.\nQuery: " + topic
        vector, = self.embeddings.embed([query])
        hits = [
            SearchHit(match, sum(a * b for a, b in zip(vector, item, strict=True)))
            for match, item in self._entries
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)
