from datetime import date
import json
import pytest

from shared.contracts.rag import RagError, SentenceMatch
from shared.database import SQLiteVocabularyStore

from rag.src.agent import RAGAgent


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, temperature=0.2):
        return self.responses.pop(0)


def test_list_topics_and_find_sentence(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "coding.md").write_text(
        "# Программирование\n\nЯ изучаю язык C, и работа с указателями требует внимания.\n",
        encoding="utf-8",
    )
    (notes / "neuro.md").write_text(
        "# Нейробиология\n\nСон помогает мозгу закреплять новые знания.\n",
        encoding="utf-8",
    )

    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    agent = RAGAgent(store=store, llm_client=FakeLLM([]), directories=[notes])

    topics = agent.list_topics(limit=5)
    assert topics == ("Программирование", "Нейробиология")

    match = agent.find_sentence("Программирование")
    assert isinstance(match, SentenceMatch)
    assert "указателями" in match.text
    assert match.source_path.endswith("coding.md")

    with pytest.raises(ValueError):
        agent.list_topics(limit=0)
    with pytest.raises(ValueError):
        agent.find_sentence("   ")


def test_refresh_vocabulary_scans_all_files_and_skips_duplicates(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "note1.md").write_text("Пишу код и делаю отладку.", encoding="utf-8")
    (notes / "note2.md").write_text("Изучаю указатели в памяти.", encoding="utf-8")

    llm = FakeLLM([
        json.dumps([{"russian": "отладка", "english": "debugging"}]),
        json.dumps([{"russian": "указатели", "english": "pointers"}]),
        json.dumps([{"russian": "отладка", "english": "debugging"}]),
        json.dumps([{"russian": "указатели", "english": "pointers"}]),
    ])
    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    agent = RAGAgent(store=store, llm_client=llm, directories=[notes])

    first = agent.refresh_vocabulary()
    assert first.added_count == 2

    second = agent.refresh_vocabulary()
    assert second.added_count == 0

    due = store.take_due(today=date.today(), limit=5)
    assert len(due) == 2


def test_refresh_vocabulary_wraps_errors_in_rag_error(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "note1.md").write_text("Тестовая заметка.", encoding="utf-8")

    class BrokenLLM:
        def chat(self, messages, temperature=0.2):
            raise RuntimeError("network down")

    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    agent = RAGAgent(store=store, llm_client=BrokenLLM(), directories=[notes])

    with pytest.raises(RagError):
        agent.refresh_vocabulary()
