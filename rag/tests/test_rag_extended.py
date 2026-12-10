"""Расширенные тесты маршрутизации, мока, синтетической ПКМ и оценки метрик."""

from pathlib import Path

from rag.datasets.generate_synthetic_pkm import generate_all
from rag.evaluation.evaluate_rag import run_evaluation
from rag.mocks.mock_rag import MockRAGAgent
from rag.src.router import classify_request
from shared.database import SQLiteVocabularyStore


def test_classify_request_types():
    assert classify_request("Обнови базу слов из заметок") == "add_words"
    assert classify_request("Пришли 5 тем из ПКМ") == "find_topics"
    assert classify_request("Найди предложение по теме Программирование") == "find_sentence"


def test_mock_rag_agent_and_router(tmp_path: Path):
    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    mock = MockRAGAgent(store=store)

    res_topics = mock.handle_request({"query": "Какие темы есть в ПКМ?", "limit": 2})
    assert res_topics["request_type"] == "find_topics"
    assert len(res_topics["result"]["topics"]) == 2

    res_sent = mock.handle_request({"query": "Найди предложение по теме Готовка", "topic": "Готовка"})
    assert res_sent["request_type"] == "find_sentence"
    assert "специи" in res_sent["result"]["sentence"].lower()

    res_add = mock.handle_request({"query": "Добавь новые слова из заметок"})
    assert res_add["request_type"] == "add_words"
    assert res_add["result"]["added_count"] >= 1


def test_synthetic_pkm_generation(tmp_path: Path):
    pkm_dir, eval_path = generate_all(tmp_path)
    files = list(pkm_dir.glob("*.md"))
    assert len(files) == 30
    assert eval_path.exists()
    avg_words = sum(len(f.read_text(encoding="utf-8").split()) for f in files) / len(files)
    assert 170 <= avg_words <= 240


def test_evaluation_pipeline_mock_csv():
    csv_path = run_evaluation(use_mock=True)
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert "request_type_accuracy" in content
    assert "synthetic_pkm_30x200" in content
