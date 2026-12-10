import json
from collections import Counter

from tutor.evaluation.run import DATASET, MIN_CASES, MODES, check_coverage, normalize


def test_dataset_has_enough_cases_for_each_accuracy_metric():
    with DATASET.open(encoding="utf-8") as dataset:
        dialogues = [json.loads(line) for line in dataset if line.strip()]

    assert min(check_coverage(dialogues).values()) >= MIN_CASES
    steps = [step for dialogue in dialogues for step in dialogue["steps"]]
    mode_counts = Counter(step["action"] for step in steps if step["action"] in MODES)
    assert all(mode_counts[mode] >= 20 for mode in MODES)

    for kind in ("grammar", "lexical"):
        answers = {
            normalize(step["message"])
            for step in steps
            if any(error_kind == kind for error_kind, _ in step.get("errors", ()))
        }
        assert len(answers) >= MIN_CASES
