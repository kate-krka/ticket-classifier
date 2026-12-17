import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import BaselineTicketClassifier

EVAL_PATH = Path("eval/eval_cases.jsonl")
THRESHOLD = 0.70


def main() -> None:
    if not EVAL_PATH.exists():
        print(f"ERROR: Eval file not found: {EVAL_PATH}")
        sys.exit(1)

    model = BaselineTicketClassifier(version="baseline-v0.1")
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
    print(f"Model version: {model.version}")
    print(f"Evaluated: {total} cases | Correct: {correct} | Accuracy: {accuracy:.2%}")
    print(f"Quality gate threshold: {THRESHOLD:.2%}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(
                f"  - [{e['id']}] ({e['case_type']}) expected={e['expected']} "
                f"got={e['predicted']} (conf={e['confidence']}) | text='{e['text']}'"
            )

    if accuracy < THRESHOLD:
        print("\nQUALITY GATE: FAILED")
        sys.exit(1)
    else:
        print("\nQUALITY GATE: PASSED")


if __name__ == "__main__":
    main()
