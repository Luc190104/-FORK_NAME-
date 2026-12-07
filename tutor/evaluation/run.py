"""Run annotated dialogues against real GigaChat and write aggregate CSV."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from shared.database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from tutor.src.agent import Turn, Tutor
from tutor.src.gigachat import GigaChat

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/dialogues.jsonl"
MODES = {"cards", "translation", "reasoning"}
VOCAB_ACTIONS = {"refresh", "add", "accept"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def matches(gold, prediction):
    return gold[0] == prediction["kind"] and (
        f" {normalize(gold[1])} " in f" {normalize(prediction['fragment'])} "
    )


def main():
    timestamp = datetime.now(timezone.utc)
    model = GigaChat()
    modes = tools = writes = turns = 0
    mode_hits = tool_hits = write_hits = action_hits = 0
    correct_errors = expected_errors = reported_errors = 0
    elapsed = 0.0
    format_errors = 0
    dataset = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    with TemporaryDirectory() as directory:
        for case in dataset:
            path = Path(directory) / f"{case['id']}.sqlite"
            store = SQLiteVocabularyStore(path)
            agent = Tutor(model, MockRag(store), store)
            for step in case["steps"]:
                start = perf_counter()
                try:
                    turn = agent.reply(step["message"])
                except ValueError:
                    format_errors += 1
                    turn = Turn("", "format_error")
                elapsed += perf_counter() - start
                turns += 1
                expected = step["action"]
                action_hits += turn.action == expected
                tools += 1
                tool_hits += (turn.action if turn.action in VOCAB_ACTIONS else None) == (
                    expected if expected in VOCAB_ACTIONS else None
                )
                if expected in MODES:
                    modes += 1
                    mode_hits += turn.action == expected
                if "added" in step:
                    writes += 1
                    correct = turn.action == expected and turn.added == step["added"]
                    if "entry" in step:
                        with sqlite3.connect(path) as connection:
                            correct &= connection.execute(
                                "SELECT 1 FROM vocabulary WHERE russian = ? AND english = ?", step["entry"]
                            ).fetchone() is not None
                    write_hits += correct
                if "errors" in step:
                    remaining = step["errors"].copy()
                    expected_errors += len(remaining)
                    reported_errors += len(turn.mistakes)
                    for mistake in turn.mistakes:
                        for error in remaining:
                            if matches(error, mistake):
                                correct_errors += 1
                                remaining.remove(error)
                                break
                print(case["id"], expected, turn.action, flush=True)
    precision = ratio(correct_errors, reported_errors)
    recall = ratio(correct_errors, expected_errors)
    metrics = {
        "model": model.model, "time_utc": timestamp.isoformat(), "dataset": DATASET.name,
        "dialogues": len(dataset), "turns": turns, "format_errors": format_errors, "action_accuracy": ratio(action_hits, turns),
        "mode_accuracy": ratio(mode_hits, modes), "tool_accuracy": ratio(tool_hits, tools),
        "vocabulary_write_accuracy": ratio(write_hits, writes), "error_precision": precision,
        "error_recall": recall, "error_f1": ratio(2 * precision * recall, precision + recall),
        "mean_response_seconds": ratio(elapsed, turns), "total_tokens": model.tokens,
    }
    path = ROOT / "evaluation" / f"{timestamp:%Y%m%dT%H%M%S%fZ}.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    print(path)


if __name__ == "__main__":
    main()
