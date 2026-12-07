from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from threading import Barrier

from shared.database import SQLiteVocabularyStore, VocabularyEntry


def test_parallel_connections_add_and_review_once(tmp_path):
    path = tmp_path / "vocabulary.sqlite"
    first_store = SQLiteVocabularyStore(path)
    second_store = SQLiteVocabularyStore(path)
    entry = VocabularyEntry("готовить", "cook")
    today = date.today()
    start_add = Barrier(2)
    start_review = Barrier(2)

    def add_and_review(store):
        start_add.wait(timeout=5)
        added = store.add_entries([entry])
        start_review.wait(timeout=5)
        return added, store.take_due(today=today)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(add_and_review, [first_store, second_store]))

    assert sorted(added for added, _ in results) == [0, 1]
    assert [card for _, cards in results for card in cards] == [entry]
    assert first_store.take_due(today=today + timedelta(days=3)) == ()
    assert first_store.take_due(today=today + timedelta(days=4)) == (entry,)
    assert second_store.take_due(today=today + timedelta(days=9)) == ()
    assert second_store.take_due(today=today + timedelta(days=10)) == (entry,)
    assert first_store.take_due(today=today + timedelta(days=18)) == ()
    assert first_store.take_due(today=today + timedelta(days=19)) == (entry,)
