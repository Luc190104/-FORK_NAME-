"""SQLite implementation of the shared vocabulary store."""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import date, timedelta
from pathlib import Path

from .vocabulary import VocabularyEntry, VocabularyStoreError


class SQLiteVocabularyStore:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).resolve()
        with self._transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS vocabulary (
                    id INTEGER PRIMARY KEY,
                    russian TEXT NOT NULL,
                    english TEXT NOT NULL,
                    added_on TEXT NOT NULL,
                    first_review_on TEXT,
                    next_review_on TEXT,
                    review_count INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (russian, english)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS daily_reviews (
                    review_on TEXT PRIMARY KEY,
                    issued_count INTEGER NOT NULL
                )
            """)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._path, timeout=5.0)) as connection:
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    yield connection
        except sqlite3.Error as error:
            raise VocabularyStoreError("SQLite vocabulary operation failed") from error

    def add_entries(self, entries: Sequence[VocabularyEntry]) -> int:
        added_on = date.today().isoformat()
        rows = []
        for entry in entries:
            russian = entry.russian.strip()
            english = entry.english.strip()
            if not russian or not english:
                raise ValueError("Vocabulary entries require both Russian and English text")
            rows.append((russian, english, added_on))

        with self._transaction() as connection:
            cursor = connection.executemany("""
                INSERT INTO vocabulary (russian, english, added_on)
                VALUES (?, ?, ?)
                ON CONFLICT (russian, english) DO NOTHING
            """, rows)
            return cursor.rowcount

    def has_entries(self) -> bool:
        with self._transaction() as connection:
            return connection.execute("SELECT 1 FROM vocabulary LIMIT 1").fetchone() is not None

    def take_due(
        self, *, today: date, limit: int = 5, cap_per_day: bool = False,
    ) -> tuple[VocabularyEntry, ...]:
        if limit < 1:
            raise ValueError("limit must be at least one")

        with self._transaction() as connection:
            review_on = today.isoformat()
            if cap_per_day:
                issued = connection.execute(
                    "SELECT issued_count FROM daily_reviews WHERE review_on = ?", (review_on,),
                ).fetchone()
                limit = max(0, limit - issued[0]) if issued else limit
            rows = connection.execute("""
                SELECT id, russian, english, review_count
                FROM vocabulary
                WHERE COALESCE(next_review_on, added_on) <= ?
                ORDER BY COALESCE(next_review_on, added_on), id
                LIMIT ?
            """, (review_on, limit)).fetchall()

            updates = []
            for entry_id, russian, english, review_count in rows:
                review_count += 1
                # Round 2.5 * review_count + 1 to the nearest day, with halves up.
                interval_days = (5 * review_count + 3) // 2
                next_review = today + timedelta(days=interval_days)
                updates.append((review_on, next_review.isoformat(), review_count, entry_id))

            connection.executemany("""
                UPDATE vocabulary
                SET first_review_on = COALESCE(first_review_on, ?),
                    next_review_on = ?,
                    review_count = ?
                WHERE id = ?
            """, updates)
            if rows:
                connection.execute("""
                    INSERT INTO daily_reviews (review_on, issued_count) VALUES (?, ?)
                    ON CONFLICT (review_on) DO UPDATE
                    SET issued_count = issued_count + excluded.issued_count
                """, (review_on, len(rows)))
            return tuple(VocabularyEntry(russian, english) for _, russian, english, _ in rows)
