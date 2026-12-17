import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import TicketClassifier

EVAL_PATH = Path("eval/eval_cases.jsonl")
THRESHOLD = 0.85


def evaluate_version(version: str, threshold: float = THRESHOLD) -> int:
    if not EVAL_PATH.exists():
        print(f"ERROR: Eval file not found: {EVAL_PATH}")
        return 1

    model = TicketClassifier(version=version)
    model.fit()

    total = 0
    correct = 0
    errors = []

    with EVAL_PATH.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            pred = model.predict(case["text"])
            total += 1
            if pred["category"] == case["expected_category"]:
                correct += 1
            else:
                errors.append({
                    "id": case["id"],
                    "case_type": case["case_type"],
                    "text": case["text"],
                    "expected": case["expected_category"],
                    "predicted": pred["category"],
                    "confidence": pred["confidence"],
                })

    accuracy = correct / total if total else 0.0
    print(f"Model version: {model.version} (ngrams={model.ngram_range}, train_size={len(model.train_data)})")
    print(f"Evaluated: {total} cases | Correct: {correct} | Accuracy: {accuracy:.2%}")
    print(f"Quality gate threshold: {threshold:.2%}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(
                f"  - [{e['id']}] ({e['case_type']}) expected={e['expected']} "
                f"got={e['predicted']} (conf={e['confidence']}) | text='{e['text']}'"
            )

    if accuracy < threshold:
        print("\nQUALITY GATE: FAILED")
        return 1

    print("\nQUALITY GATE: PASSED")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ticket classifier on eval set.")
    parser.add_argument("--version", default="candidate-v0.2", help="Model version to evaluate")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Minimum accuracy threshold")
    args = parser.parse_args()
    sys.exit(evaluate_version(args.version, args.threshold))


if __name__ == "__main__":
    main()
