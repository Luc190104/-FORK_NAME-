from shared.contracts.rag import SentenceMatch, VocabularyUpdate
from shared.database.vocabulary import VocabularyEntry


class MockRag:
    sentences = {
        "Готовка": "Я люблю готовить дома, потому что это помогает экономить.",
        "Программирование": "Я изучаю C, и это очень трудно.",
        "Нейробиология": "Сон помогает мозгу запоминать новые сведения.",
    }

    def __init__(self, store):
        self.store = store
        self.directories = ()

    def list_topics(self, limit=5):
        if limit < 1:
            raise ValueError("limit must be positive")
        return tuple(self.sentences)[:limit]

    def find_sentence(self, topic):
        if not topic.strip():
            raise ValueError("topic must not be blank")
        text = self.sentences.get(topic)
        return SentenceMatch(text, "mock/notes.md") if text else None

    def refresh_vocabulary(self):
        entries = tuple(VocabularyEntry(ru, en) for ru, en in [
            ("устройство", "device"), ("обнимать", "hug"), ("процессор", "processor"),
            ("звезда", "star"), ("галстук", "tie"),
        ])
        return VocabularyUpdate(self.store.add_entries(entries))
