import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import TicketClassifier

EVAL_PATH = Path("eval/eval_cases.jsonl")
ARTIFACTS_DIR = Path("artifacts")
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
    gate_passed = accuracy >= threshold

    # Формируем структурированный отчёт
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": model.version,
        "ngram_range": list(model.ngram_range),
        "train_size": len(model.train_data),
        "eval_file": str(EVAL_PATH).replace("\\", "/"),
        "total_cases": total,
        "correct_cases": correct,
        "accuracy": round(accuracy, 4),
        "threshold": threshold,
        "quality_gate": "PASSED" if gate_passed else "FAILED",
        "errors": errors,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = ARTIFACTS_DIR / f"eval_{version}.json"
    with report_path.open("w", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)

    print(f"Model version: {model.version} (ngrams={model.ngram_range}, train_size={len(model.train_data)})")
    print(f"Evaluated: {total} cases | Correct: {correct} | Accuracy: {accuracy:.2%}")
    print(f"Quality gate threshold: {threshold:.2%}")
    print(f"Report saved to: {report_path}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(
                f"  - [{e['id']}] ({e['case_type']}) expected={e['expected']} "
                f"got={e['predicted']} (conf={e['confidence']}) | text='{e['text']}'"
            )

    if not gate_passed:
        print("\nQUALITY GATE: FAILED")
        return 1

    print("\nQUALITY GATE: PASSED")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ticket classifier and save report.")
    parser.add_argument("--version", default="candidate-v0.2", help="Model version to evaluate")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Minimum accuracy threshold")
    args = parser.parse_args()
    sys.exit(evaluate_version(args.version, args.threshold))


if __name__ == "__main__":
    main()
