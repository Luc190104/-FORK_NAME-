"""Тесты маршрутизации, синтетической ПКМ и оценки метрик."""

import csv
from pathlib import Path

import pytest

from rag.datasets.generate_synthetic_pkm import generate_all
from rag.evaluation import evaluate_rag
from rag.src.embeddings import LocalEmbeddings
from rag.src.gigachat import GigaChatClient
from rag.src.router import classify_request


def test_classify_request_types():
    assert classify_request("Обнови базу слов из заметок") == "add_words"
    assert classify_request("Пришли 5 тем из ПКМ") == "find_topics"
    assert classify_request("Найди предложение по теме Программирование") == "find_sentence"


def test_synthetic_pkm_generation(tmp_path: Path):
    pkm_dir, eval_path = generate_all(tmp_path)
    files = list(pkm_dir.glob("*.md"))
    assert len(files) == 30
    assert eval_path.exists()
    avg_words = sum(len(f.read_text(encoding="utf-8").split()) for f in files) / len(files)
    assert 170 <= avg_words <= 240


def test_evaluation_writes_metrics_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_rag, "RESULTS", tmp_path)
    monkeypatch.setattr(LocalEmbeddings, "embed", lambda self, texts: [(1.0,)] * len(texts))
    monkeypatch.setattr(
        GigaChatClient, "chat",
        lambda self, messages, **kwargs: '[{"russian":"отладка","english":"debugging"}]',
    )
    csv_path = evaluate_rag.run_evaluation()
    with csv_path.open(encoding="utf-8") as file:
        row, = csv.DictReader(file)
    assert row["dataset"] == "synthetic_pkm_30x200"
    assert int(row["semantic_cases"]) == len(evaluate_rag.semantic_cases())
    assert float(row["request_type_accuracy"]) == 1.0
    assert int(row["vocabulary_pairs"]) == 1
    assert float(row["vocabulary_reference_match_rate"]) > 0


@pytest.mark.parametrize("case", evaluate_rag.semantic_cases(), ids=lambda case: case["query"])
def test_semantic_case_has_source_and_routes_to_search(case):
    assert (evaluate_rag.DATASETS / "synthetic_pkm" / case["source"]).is_file()
    assert classify_request(f'Найди предложение про {case["query"]}') == "find_sentence"
