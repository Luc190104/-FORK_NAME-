"""Оценка метрик RAG-агента и сохранение сводки в CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

from rag.datasets.generate_synthetic_pkm import generate_all
from rag.mocks.mock_rag import MockRAGAgent
from rag.src.agent import RAGAgent
from shared.database import SQLiteVocabularyStore


def _is_valid_translation_pair(russian: str, english: str) -> bool:
    ru_ok = bool(re.search(r"[А-Яа-яЁё]", russian or ""))
    en_ok = bool(re.search(r"[A-Za-z]", english or ""))
    return ru_ok and en_ok and russian.strip().lower() != english.strip().lower()


def run_evaluation(use_mock: bool = False, max_files_for_refresh: int = 3) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    datasets_dir = repo_root / "rag" / "datasets"
    pkm_dir = datasets_dir / "synthetic_pkm"
    eval_path = datasets_dir / "eval_dataset.json"

    if not pkm_dir.exists() or len(list(pkm_dir.glob("*.md"))) < 30 or not eval_path.exists():
        pkm_dir, eval_path = generate_all(datasets_dir)

    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    results_dir = repo_root / "rag" / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Перехватываем реальный usage.total_tokens из ответов GigaChat-2
    api_tokens = {"prompt": 0, "completion": 0, "total": 0}
    orig_request = requests.Session.request

    def _tracked_request(self, method, url, *args, **kwargs):
        resp = orig_request(self, method, url, *args, **kwargs)
        try:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("usage"), dict):
                usage = data["usage"]
                api_tokens["prompt"] += int(usage.get("prompt_tokens", 0) or 0)
                api_tokens["completion"] += int(usage.get("completion_tokens", 0) or 0)
                api_tokens["total"] += int(usage.get("total_tokens", 0) or 0)
        except Exception:
            pass
        return resp

    requests.Session.request = _tracked_request
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = SQLiteVocabularyStore(tmp_path / "eval_vocab.sqlite")

            refresh_dir = tmp_path / "pkm_subset"
            refresh_dir.mkdir()
            for f in sorted(pkm_dir.glob("*.md"))[:max_files_for_refresh]:
                (refresh_dir / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

            if use_mock:
                agent_full = MockRAGAgent(store=store, directories=[pkm_dir])
                agent_refresh = MockRAGAgent(store=store, directories=[refresh_dir])
                model_name = "MockRAGAgent"
            else:
                agent_full = RAGAgent(store=store, directories=[pkm_dir])
                agent_refresh = RAGAgent(store=store, directories=[refresh_dir])
                model_name = "GigaChat-2"

            correct_types = 0
            latencies_by_type: dict[str, list[float]] = {
                "add_words": [],
                "find_sentence": [],
                "find_topics": [],
            }
            all_latencies: list[float] = []
            did_refresh = False

            for case in cases:
                expected = case["expected_type"]
                predicted = agent_full.classify_request(case["query"])
                if predicted == expected:
                    correct_types += 1

                if expected == "add_words" and did_refresh:
                    t0 = time.perf_counter()
                    _ = agent_refresh.classify_request(case["query"])
                    elapsed = time.perf_counter() - t0
                else:
                    target_agent = agent_refresh if expected == "add_words" else agent_full
                    out = target_agent.handle_request(case)
                    elapsed = out["latency_sec"]
                    if expected == "add_words":
                        did_refresh = True

                latencies_by_type[expected].append(elapsed)
                all_latencies.append(elapsed)

            due_entries = store.take_due(today=date.today(), limit=50)
            if due_entries:
                valid_pairs = sum(1 for e in due_entries if _is_valid_translation_pair(e.russian, e.english))
                translation_acc = valid_pairs / len(due_entries)
            else:
                translation_acc = 0.0

            if use_mock:
                total_tokens = 0
            elif api_tokens["total"] > 0:
                total_tokens = api_tokens["total"]
            else:
                # Резервная оценка (вход + реально добавленные пары), если API не вернул usage
                in_chars = sum(len(f.read_text(encoding="utf-8")) for f in refresh_dir.glob("*.md"))
                out_chars = sum(len(e.russian) + len(e.english) for e in due_entries)
                total_tokens = max(1, (in_chars + out_chars) // 4)
    finally:
        requests.Session.request = orig_request

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f"rag_metrics_{ts}.csv"

    row = {
        "timestamp_utc": ts,
        "model": model_name,
        "dataset": "synthetic_pkm_30x200",
        "cases_total": len(cases),
        "request_type_accuracy": round(correct_types / len(cases), 4),
        "translation_context_accuracy": round(translation_acc, 4),
        "avg_latency_add_words_sec": _avg(latencies_by_type["add_words"]),
        "avg_latency_find_sentence_sec": _avg(latencies_by_type["find_sentence"]),
        "avg_latency_find_topics_sec": _avg(latencies_by_type["find_topics"]),
        "avg_latency_overall_sec": _avg(all_latencies),
        "estimated_tokens": total_tokens,
    }

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print("Результаты оценки RAG:")
    for k, v in row.items():
        print(f"  {k}: {v}")
    if api_tokens["total"] > 0:
        print(f"  (из API GigaChat-2: prompt={api_tokens['prompt']}, completion={api_tokens['completion']})")
    print(f"CSV сохранён: {csv_path}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Оценка метрик RAG-агента")
    parser.add_argument("--mock", action="store_true", help="Запуск на MockRAGAgent без API")
    parser.add_argument("--files", type=int, default=3, help="Сколько файлов ПКМ прогнать через refresh_vocabulary")
    args = parser.parse_args()
    run_evaluation(use_mock=args.mock, max_files_for_refresh=args.files)
