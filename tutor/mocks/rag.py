import json
import re

from database.vocabulary import VocabularyEntry, VocabularyStoreError


class MockRag:
    sentences = {
        "Готовка": "Я люблю готовить дома, потому что это помогает экономить.",
        "Программирование": "Я изучаю C, и это очень трудно.",
        "Нейробиология": "Сон помогает мозгу запоминать новые сведения.",
    }

    def __init__(self, store):
        self.store = store

    def request(self, message: str) -> str:
        limit = re.fullmatch(r"List up to ([1-9][0-9]*) topics from my PKM\.", message)
        sentence = re.fullmatch(r"Find a Russian sentence in my PKM for this topic: (.+)", message)
        if limit:
            topics = list(self.sentences)[:int(limit[1])]
            result = {"status": "ok", "topics": topics} if topics else {"status": "not_found"}
        elif sentence:
            text = self.sentences.get(sentence[1])
            result = (
                {"status": "ok", "sentence": text, "source_path": "/mock/notes.md"}
                if text else {"status": "not_found"}
            )
        elif message == "Refresh the vocabulary from my PKM.":
            entries = tuple(VocabularyEntry(ru, en) for ru, en in [
                ("устройство", "device"), ("обнимать", "hug"), ("процессор", "processor"),
                ("звезда", "star"), ("галстук", "tie"),
            ])
            try:
                result = {"status": "ok", "added_count": self.store.add_entries(entries)}
            except VocabularyStoreError:
                result = {"status": "error", "error": "Vocabulary storage failed."}
        else:
            result = {"status": "error", "error": "Unknown request."}
        return json.dumps(result, ensure_ascii=False)
