from collections import deque

from shared.database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from tutor.src.agent import Tutor


class FakeModel:
    def __init__(self, *responses):
        self.responses = deque(responses)

    def ask(self, instruction, context, *, required=None):
        return self.responses.popleft()


def test_translation_grounds_exercise_and_saves_after_confirmation(tmp_path):
    model = FakeModel(
        {"action": "translation"},
        {"feedback": "Пропущено «очень».", "mistakes": [
            {"kind": "lexical", "fragment": "очень", "correction": "very"}
        ], "entries": [{"russian": "очень", "english": "very"}]},
    )
    store = SQLiteVocabularyStore(tmp_path / "words.sqlite")
    rag = MockRag(store)
    tutor = Tutor(model, rag, store)
    assert "Программирование" in tutor.reply("Хочу перевод").text
    assert rag.sentences["Программирование"] in tutor.reply("Программирование").text
    assert tutor.reply("I learn C and it is hard.").mistakes[0]["kind"] == "lexical"
    assert tutor.reply("Да").added == 1


def test_cards_fill_an_empty_store(tmp_path):
    store = SQLiteVocabularyStore(tmp_path / "words.sqlite")
    tutor = Tutor(FakeModel({"action": "cards"}), MockRag(store), store, daily_limit=3)
    assert tutor.reply("Дай карточки").action == "cards"
    assert len(tutor.cards) == 3


def test_empty_topics_and_limited_history(tmp_path):
    store = SQLiteVocabularyStore(tmp_path / "words.sqlite")
    rag = MockRag(store)
    rag.sentences = {}
    tutor = Tutor(FakeModel(*[{"action": "reasoning"}] * 6), rag, store)
    for _ in range(6):
        assert "нет доступных тем" in tutor.reply("Дай тему").text
    assert len(tutor.history) == 10
