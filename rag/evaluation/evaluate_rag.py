"""Оценка маршрутизации, семантического поиска и извлечения лексики."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

from rag.mocks.mock_rag import MockRAGAgent
from rag.src.agent import RAGAgent
from rag.src.gigachat import GigaChatClient
from rag.src.router import classify_request, handle_request
from shared.database import SQLiteVocabularyStore

RAG_DIR = Path(__file__).resolve().parents[1]
DATASETS = RAG_DIR / "datasets"
SEMANTIC_DATA = DATASETS / "semantic_queries.tsv"
RESULTS = RAG_DIR / "evaluation" / "results"


def semantic_cases() -> list[dict[str, str]]:
    with SEMANTIC_DATA.open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file, delimiter="\t"))
    if len({case["query"] for case in cases}) < 100:
        raise ValueError("Для оценки поиска нужны минимум 100 уникальных запросов.")
    return cases


def semantic_metrics(agent: RAGAgent, cases: list[dict[str, str]]) -> dict:
    start = perf_counter()
    agent.index_documents()
    index_time = perf_counter() - start
    ranks, latencies, returned = [], [], []
    rejected = 0
    for case in cases:
        start = perf_counter()
        hits = agent.search_sentences(case["query"])
        latencies.append(perf_counter() - start)
        sources = list(dict.fromkeys(Path(hit.match.source_path).name for hit in hits))
        source = case["source"]
        ranks.append(sources.index(source) + 1 if source in sources else 0)
        accepted = bool(hits and hits[0].score >= agent.min_similarity)
        rejected += not accepted
        returned.append(accepted and sources[0] == source)
    return {
        "semantic_cases": len(cases),
        "min_similarity": agent.min_similarity,
        "source_accuracy_at_1": mean(returned),
        "source_top_rank_accuracy": mean(rank == 1 for rank in ranks),
        "source_no_result_rate": rejected / len(cases),
        "source_recall_at_3": mean(0 < rank <= 3 for rank in ranks),
        "source_mrr": mean(1 / rank if rank else 0 for rank in ranks),
        "index_time_sec": index_time,
        "avg_semantic_query_sec": mean(latencies),
    }


def vocabulary_metrics(entries) -> dict:
    """Сравнивает сохранённые пары с эталонами для полного корпуса."""
    def normalize(text):
        return " ".join(text.casefold().replace("ё", "е").split())

    with (DATASETS / "vocabulary_reference.tsv").open(encoding="utf-8") as file:
        references = {
            normalize(row["russian"]): set(map(normalize, row["english"].split("|")))
            for row in csv.DictReader(file, delimiter="\t")
        }
    if len(references) < 100:
        raise ValueError("Для оценки словаря нужны минимум 100 эталонных выражений.")
    found = defaultdict(set)
    for entry in entries:
        found[normalize(entry.russian)].add(normalize(entry.english))
    matched = [
        bool(found[russian] & variants) for russian, variants in references.items()
    ]
    return {
        "vocabulary_reference_cases": len(references),
        "vocabulary_reference_coverage": mean(russian in found for russian in references),
        "vocabulary_reference_match_rate": mean(matched),
    }


def run_evaluation(use_mock: bool = False, max_files_for_refresh: int = 30) -> Path:
    if max_files_for_refresh < 1:
        raise ValueError("Число файлов для обновления словаря должно быть положительным.")
    pkm_dir = DATASETS / "synthetic_pkm"
    requests = json.loads((DATASETS / "eval_dataset.json").read_text(encoding="utf-8"))
    cases = semantic_cases()
    routing = [
        (case["query"], case["expected_type"]) for case in requests
    ] + [(f'Найди предложение про {case["query"]}', "find_sentence") for case in cases]
    latencies = defaultdict(list)
    row = {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        store = SQLiteVocabularyStore(temp / "vocab.sqlite")
        subset = temp / "notes"
        subset.mkdir()
        for path in sorted(pkm_dir.glob("*.md"))[:max_files_for_refresh]:
            (subset / path.name).write_bytes(path.read_bytes())

        if use_mock:
            full = MockRAGAgent(store=store, directories=[pkm_dir])
            refresh = full
            chat = None
        else:
            chat = GigaChatClient()
            chat.chat([{"role": "user", "content": "Ответь одним словом: готов."}])
            full = RAGAgent(store=store, directories=[pkm_dir], llm_client=chat)
            refresh = RAGAgent(store=store, directories=[subset], llm_client=chat)
            row["embedding_model"] = full.index.embeddings.model
            row.update(semantic_metrics(full, cases))

        for case in requests:
            kind = classify_request(case["query"])
            if kind == "add_words" and latencies[kind]:
                continue  # Каждая формулировка проверяется в метрике маршрутизации.
            target = refresh if kind == "add_words" else full
            result = handle_request(target, case)
            latencies[kind].append(result["latency_sec"])

        entries = store.take_due(today=date.today(), limit=10000)
        well_formed = sum(
            bool(re.search("[А-Яа-яЁё]", entry.russian) and re.search("[A-Za-z]", entry.english))
            for entry in entries
        )
        if not use_mock and max_files_for_refresh >= 30:
            row.update(vocabulary_metrics(entries))
        row.update(
            timestamp_utc=stamp,
            model=chat.model if chat else "MockRAGAgent",
            dataset="synthetic_pkm_30x200",
            routing_cases=len(routing),
            request_type_accuracy=mean(classify_request(query) == expected for query, expected in routing),
            vocabulary_pairs=len(entries),
            vocabulary_pair_format_rate=well_formed / len(entries) if entries else "",
            gigachat_total_tokens=chat.total_tokens if chat else 0,
            avg_latency_overall_sec=mean(value for times in latencies.values() for value in times),
        )
        for kind, times in sorted(latencies.items()):
            row[f"avg_latency_{kind}_sec"] = mean(times)

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"rag_metrics_{stamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--files", type=int, default=30)
    options = parser.parse_args()
    run_evaluation(use_mock=options.mock, max_files_for_refresh=options.files)
