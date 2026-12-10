"""Stateful tutor with deterministic tools and model-driven decisions."""
from dataclasses import asdict, dataclass
from datetime import date
import re

from shared.contracts.rag import RagError
from shared.database.vocabulary import VocabularyEntry


@dataclass(frozen=True)
class Turn:
    text: str
    action: str
    mistakes: tuple = ()
    added: int = 0


class Tutor:
    def __init__(self, model, rag, store, daily_limit=5):
        if daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        self.model, self.rag, self.store = model, rag, store
        self.daily_limit = daily_limit
        self.history = []
        self.mode = ""
        self.exercise = ""
        self.cards = ()
        self.pending = ()
        self.topics = ()

    def reply(self, message):
        message = message.strip()
        if not message:
            return Turn("Напишите сообщение.", "chat")
        try:
            turn = self._reply(message)
        except RagError:
            turn = Turn("Не удалось обратиться к RAG. Попробуйте ещё раз.", "rag_error")
        self.history = (self.history + [{"user": message}, {"tutor": turn.text}])[-10:]
        return turn

    def _reply(self, message):
        selection = message.casefold().strip(" .!?")
        for index, topic in enumerate(self.topics, 1):
            if selection in (topic.casefold(), str(index)):
                return self._exercise(topic)
        if selection in {"да", "да, добавь", "да, добавьте", "добавь"}:
            if self.pending:
                return self._save(self.pending, "accept")
            if selection != "да":
                return Turn("Укажите слова или выражения, которые хотите добавить.", "chat")
        if self.exercise and (
            re.match(r"[A-Za-z]", message)
            or (self.mode == "cards" and "," in message and not re.match(
                r"(добав|сохран|хочу|давай|покажи|обнов)", message.casefold()
            ))
        ):
            return self._grade(message)
        result = self.model.ask(
            "Ты классификатор намерений тьютора. Смотри прежде всего на message. Определи действие: "
            "cards (новые карточки), translation (практика перевода на английский), "
            "reasoning (письменное рассуждение), refresh (обновить базу из заметок), "
            "topic (выбор темы, включая её номер), answer (ответ на упражнение), "
            "accept или reject (согласие или отказ от предложенных слов), "
            "add (явная просьба сохранить слова из чата), chat (остальное). "
            "Верни action, topic (точное название из списка), reply (краткий ответ для chat), "
            "entries (массив объектов для add, например [{\"russian\":\"кошка\",\"english\":\"cat\"}]). "
            "Если exercise непустое и сообщение похоже на выполненное задание (английский текст, "
            "или список переводов для карточек), выбери answer. Начинай новый режим только по явной просьбе. "
            "Например «дай тему для письменного рассуждения» — reasoning, «хочу поизучать слова» — cards, "
            "«обнови базу слов из моих заметок» — refresh, «дай задание на перевод» — translation. "
            "Минимальный формат: {\"action\":\"reasoning\"}.",
            {"message": message, "mode": self.mode, "exercise": self.exercise,
             "topics": self.topics, "pending": [asdict(entry) for entry in self.pending],
             "history": self.history}, required="action",
        )
        action = result.get("action")
        if action in {"translation", "reasoning"}:
            topics = self.rag.list_topics(limit=5)
            self.mode, self.exercise, self.topics, self.pending = action, "", topics, ()
            text = "\n".join(f"{i}. {topic}" for i, topic in enumerate(topics, 1))
            return Turn(f"Выберите тему.\n\n{text}" if topics else "В заметках нет доступных тем.", action)
        if action == "topic" and self.topics:
            return self._exercise(result.get("topic"))
        if action == "refresh":
            added = self.rag.refresh_vocabulary().added_count
            return Turn(f"Добавлено из заметок: {added}.", action, added=added)
        if action == "cards":
            self.cards = self.store.take_due(today=date.today(), limit=self.daily_limit)
            if not self.cards:
                self.rag.refresh_vocabulary()
                self.cards = self.store.take_due(today=date.today(), limit=self.daily_limit)
            self.mode, self.topics, self.pending = action, (), ()
            self.exercise = "\n".join(f"{i}. {card.english}" for i, card in enumerate(self.cards, 1))
            return Turn("Переведите на русский.\n\n" + self.exercise if self.cards
                        else "На сегодня нет карточек для повторения.", action)
        if action == "answer" and self.exercise:
            return self._grade(message)
        if action == "reject" and self.pending:
            self.pending = ()
            return Turn("Хорошо, пропустим.", action)
        if action in {"accept", "add"}:
            entries = self.pending if action == "accept" else self._entries(result)
            if entries:
                return self._save(entries, action)
            return Turn("Укажите слова или выражения, которые хотите добавить.", "chat")
        return Turn(result.get("reply") or "Могу предложить карточки, перевод или рассуждение.", "chat")

    def _save(self, entries, action):
        added = self.store.add_entries(entries)
        self.pending = ()
        return Turn(f"Добавлено в словарь: {added}.", action, added=added)

    def _exercise(self, topic):
        if topic not in self.topics:
            return Turn("Выберите тему из списка.", "topic")
        if self.mode == "translation":
            match = self.rag.find_sentence(topic)
            if match is None:
                return Turn("По этой теме нет предложения. Выберите другую тему.", "topic")
            exercise = match.text
            text = f"Переведите на английский.\n\n{exercise}\n\nИсточник: `{match.source_path}`"
        else:
            exercise = self.model.ask(
                "Сформулируй открытый вопрос на английском для короткого письменного рассуждения. "
                "Верни поле question.", {"topic": topic}, required="question",
            )["question"]
            text = f"{exercise}\n\nНапишите абзац на английском. Незнакомые слова можно написать по-русски."
        self.topics, self.exercise = (), exercise
        return Turn(text, "topic")

    def _grade(self, message):
        result = self.model.ask(
            "Проверь ответ ученика по заданию. Для перевода оцени точность смысла. "
            "Для рассуждения оцени грамматику, лексику, ясность и связность. Для карточек "
            "проверь каждую карточку согласно русскому переводу. Верни feedback по-русски "
            "с исправленным вариантом, кратким правилом и упражнением при грамматической ошибке. "
            "Верни mistakes как список объектов kind (grammar или lexical), fragment (дословный "
            "фрагмент ответа или исходника при пропуске) и correction. Не отмечай стилистические "
            "предпочтения как ошибки. Верни entries (russian и english) для подтверждённых "
            "лексических пробелов, иначе пустой список. Русские слова внутри английского ответа "
            "считай лексическими пробелами и предложи английские эквиваленты. Пропуск значимого "
            "слова исходника отмечай как lexical, укажи пропущенное русское слово в fragment. "
            "Пример формата: {\"feedback\":\"Вместо кошка напиши cat.\","
            "\"mistakes\":[{\"kind\":\"lexical\",\"fragment\":\"кошка\",\"correction\":\"cat\"}],"
            "\"entries\":[{\"russian\":\"кошка\",\"english\":\"cat\"}]}.",
            {"mode": self.mode, "exercise": self.exercise, "answer": message,
             "cards": [asdict(card) for card in self.cards] if self.mode == "cards" else []}, required="feedback",
        )
        feedback = result["feedback"]
        self.pending = self._entries(result)
        if self.pending:
            pairs = ", ".join(f"{entry.russian} → {entry.english}" for entry in self.pending)
            feedback += f"\n\nДобавить в словарь? {pairs}"
        mistakes = result.get("mistakes")
        if not isinstance(mistakes, list):
            mistakes = []
        return Turn(feedback, "answer", tuple(
            mistake for mistake in mistakes if isinstance(mistake, dict)
            and mistake.get("kind") in ("grammar", "lexical")
            and isinstance(mistake.get("fragment"), str)
        ))

    @staticmethod
    def _entries(result):
        entries = []
        items = result.get("entries")
        if isinstance(items, dict):
            items = [items] if {"russian", "english"} <= items.keys() else [
                {"russian": key, "english": value} for key, value in items.items()
            ]
        for pair in items if isinstance(items, list) else ():
            if not isinstance(pair, dict):
                continue
            russian, english = pair.get("russian"), pair.get("english")
            if isinstance(russian, str) and isinstance(english, str) and russian.strip() and english.strip():
                entries.append(VocabularyEntry(russian.strip(), english.strip()))
        return tuple(entries)
