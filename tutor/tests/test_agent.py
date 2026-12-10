from collections import deque
import json

import pytest

from database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat


class FakeModel:
    def __init__(self, *responses):
        self.responses = deque(responses)

    def ask(self, instruction, context, *, required=None):
        return self.responses.popleft()


def test_translation_grounds_exercise_and_saves_after_confirmation(tmp_path):
    model = FakeModel(
        {"action": "translation"},
        {"action": "answer"},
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


def test_daily_limit_applies_across_chats(tmp_path):
    path = tmp_path / "words.sqlite"
    store = SQLiteVocabularyStore(path)
    first = Tutor(FakeModel({"action": "cards"}), MockRag(store), store, daily_limit=3)
    first.reply("Дай карточки")
    assert len(first.cards) == 3

    reopened = SQLiteVocabularyStore(path)
    second = Tutor(FakeModel({"action": "cards"}), MockRag(reopened), reopened, daily_limit=3)
    assert "нет доступных карточек" in second.reply("Ещё карточки").text


def test_invalid_rag_response_is_reported_as_rag_error(tmp_path):
    class BrokenRag:
        def request(self, message):
            return '{"status":"ok","topics":"Программирование"}'

    store = SQLiteVocabularyStore(tmp_path / "words.sqlite")
    tutor = Tutor(FakeModel({"action": "translation"}), BrokenRag(), store)
    assert tutor.reply("Дай перевод").action == "rag_error"


@pytest.mark.parametrize("message", [
    "Что ты умеешь?",
    "Какие упражнения есть?",
    "А перевод тоже можно практиковать?",
    "What can you do?",
])
def test_capabilities_during_exercise(tmp_path, monkeypatch, message):
    store = SQLiteVocabularyStore(tmp_path / "words.sqlite")
    model = GigaChat.__new__(GigaChat)
    responses = deque([{"action": "cards"}, {"action": "capabilities"}])
    requests = []

    def generate(body):
        requests.append(json.loads(body)["messages"])
        return json.dumps(responses.popleft())

    monkeypatch.setattr(model, "_generate", generate)
    tutor = Tutor(model, MockRag(store), store)
    assert tutor.reply("Покажи карточки").action == "cards"
    exercise = tutor.exercise
    cards = tutor.cards

    turn = tutor.reply(message)

    assert turn.action == "chat"
    assert "карточки" in turn.text
    assert "для перевода на английский" in turn.text
    assert "письменного рассуждения на английском" in turn.text
    assert (tutor.mode, tutor.exercise, tutor.cards) == ("cards", exercise, cards)
    system, user = requests[-1]
    assert system["role"] == "system"
    assert "репетитор по английскому языку" in system["content"]
    assert "capabilities" in system["content"]
    assert json.loads(user["content"])["message"] == message
