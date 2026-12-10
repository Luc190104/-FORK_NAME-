"""Run annotated dialogues against real GigaChat and write aggregate CSV."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from database.sqlite_vocabulary import SQLiteVocabularyStore
from tutor.mocks.rag import MockRag
from contracts import Turn
from database.vocabulary import VocabularyStoreError
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/dialogues.jsonl"
MODES = {"cards", "translation", "reasoning"}
VOCAB_ACTIONS = {"add", "accept", "store_error"}
MIN_CASES = 100


def check_coverage(dataset):
    steps = [step for case in dataset for step in case["steps"]]
    counts = {
        "action": len(steps),
        "add_call": len(steps),
        "add_call_positive": sum(step["action"] in VOCAB_ACTIONS for step in steps),
        "add_call_negative": sum(step["action"] not in VOCAB_ACTIONS for step in steps),
        "mode": sum(step["action"] in MODES for step in steps),
        "vocabulary_write": sum("added" in step for step in steps),
        "dependency_error": sum("failure_message" in step for step in steps),
    }
    for kind in ("grammar", "lexical"):
        counts[f"{kind}_answer"] = sum(
            any(error[0] == kind for error in step.get("errors", ())) for step in steps
        )
    ids = {case["id"] for case in dataset}
    if len(ids) != len(dataset):
        raise ValueError("Dialogue identifiers must be unique")
    insufficient = {metric: count for metric, count in counts.items() if count < MIN_CASES}
    if insufficient:
        raise ValueError(f"Fewer than {MIN_CASES} cases for: {insufficient}")
    return counts


class ObservedStore(SQLiteVocabularyStore):
    def __init__(self, path, failure=None):
        super().__init__(path)
        self.failure = failure
        self.writes = 0

    def add_entries(self, entries):
        self.writes += 1
        if self.failure == "store":
            raise VocabularyStoreError("Simulated write failure")
        return super().add_entries(entries)


class ObservedRag(MockRag):
    def __init__(self, store, failure=None):
        super().__init__(store)
        self.failure = failure
        self.writes = 0

    def request(self, message):
        if self.failure == "rag" or (
            self.failure == "rag_sentence" and message.startswith("Find a Russian sentence")
        ):
            return json.dumps({"status": "error", "error": "Simulated RAG failure"})
        writes_before = self.store.writes
        try:
            return super().request(message)
        finally:
            self.writes += self.store.writes - writes_before


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def matches(gold, prediction):
    return gold[0] == prediction["kind"] and (
        f" {normalize(gold[1])} " in f" {normalize(prediction['fragment'])} "
    )


def main():
    dataset = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    coverage = check_coverage(dataset)
    timestamp = datetime.now(timezone.utc)
    model = GigaChat()
    modes = tools = writes = turns = 0
    mode_hits = tool_hits = write_hits = action_hits = 0
    error_counts = {kind: [0, 0, 0] for kind in ("grammar", "lexical")}
    failure_cases = failure_hits = 0
    elapsed = 0.0
    format_errors = 0
    with TemporaryDirectory() as directory:
        for case in dataset:
            path = Path(directory) / f"{case['id']}.sqlite"
            store = ObservedStore(path, case.get("failure"))
            rag = ObservedRag(store, case.get("failure"))
            if "sentence" in case:
                rag.sentences = {"Программирование": case["sentence"]}
            agent = Tutor(model, rag, store)
            for step in case["steps"]:
                writes_before = store.writes
                rag_writes_before = rag.writes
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
                direct_writes = store.writes - writes_before - (rag.writes - rag_writes_before)
                tool_hits += direct_writes == int(expected in VOCAB_ACTIONS)
                if "failure_message" in step:
                    failure_cases += 1
                    failure_hits += (
                        turn.action == expected and step["failure_message"] in turn.text.casefold()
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
                    for kind, _ in remaining:
                        error_counts[kind][1] += 1
                    for mistake in turn.mistakes:
                        counts = error_counts[mistake["kind"]]
                        counts[2] += 1
                        for error in remaining:
                            if matches(error, mistake):
                                counts[0] += 1
                                remaining.remove(error)
                                break
                print(case["id"], expected, turn.action, flush=True)
    def error_metrics(label, counts):
        correct, expected, reported = counts
        precision = ratio(correct, reported)
        recall = ratio(correct, expected)
        return {
            f"{label}_precision": precision,
            f"{label}_recall": recall,
            f"{label}_f1": ratio(2 * precision * recall, precision + recall),
            f"{label}_expected": expected,
            f"{label}_reported": reported,
        }

    metrics = {
        "model": model.model, "time_utc": timestamp.isoformat(), "dataset": DATASET.name,
        "dialogues": len(dataset), "turns": turns, "format_errors": format_errors, "action_accuracy": ratio(action_hits, turns),
        "mode_accuracy": ratio(mode_hits, modes),
        "add_call_accuracy": ratio(tool_hits, tools),
        "vocabulary_write_accuracy": ratio(write_hits, writes),
        "dependency_error_accuracy": ratio(failure_hits, failure_cases),
        **{f"{metric}_cases": count for metric, count in coverage.items()},
        **error_metrics("error", tuple(map(sum, zip(*error_counts.values())))),
        **error_metrics("grammar", error_counts["grammar"]),
        **error_metrics("lexical", error_counts["lexical"]),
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
