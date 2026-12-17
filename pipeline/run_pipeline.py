import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.evaluate import EVAL_PATH, THRESHOLD, evaluate_version
from pipeline.log_mlflow import log_run


def step_prepare(eval_path: Path) -> bool:
    print("\n=== [1/4] PREPARE ===")
    if not eval_path.exists():
        print(f"ERROR: Eval dataset not found: {eval_path}")
        return False

    required_keys = {"id", "text", "expected_category"}
    count = 0
    with eval_path.open("r", encoding="utf-8-sig") as f:
        for idx, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"ERROR: Invalid JSON on line {idx}: {exc}")
                return False
            if not required_keys.issubset(item.keys()):
                missing = required_keys - set(item.keys())
                print(f"ERROR: Line {idx} missing keys: {sorted(missing)}")
                return False
            count += 1

    if count == 0:
        print("ERROR: Eval dataset is empty.")
        return False

    print(f"Prepared eval set OK: {count} cases from {eval_path.as_posix()}")
    return True


def step_evaluate(version: str, threshold: float) -> bool:
    print("\n=== [2/4] EVALUATE ===")
    exit_code = evaluate_version(version=version, threshold=threshold)
    return exit_code == 0


def step_validate(version: str, threshold: float) -> bool:
    print("\n=== [3/4] VALIDATE ===")
    report_path = Path("artifacts") / f"eval_{version}.json"
    if not report_path.exists():
        print(f"ERROR: Report not found for validation: {report_path}")
        return False

    with report_path.open("r", encoding="utf-8-sig") as f:
        report = json.load(f)

    accuracy = float(report.get("accuracy", 0.0))
    gate = report.get("quality_gate")
    if gate != "PASSED" or accuracy < threshold:
        print(
            f"VALIDATION FAILED: gate={gate}, accuracy={accuracy:.2%}, "
            f"required_threshold={threshold:.2%}"
        )
        return False

    print(
        f"VALIDATION PASSED: gate={gate}, accuracy={accuracy:.2%} "
        f"(threshold={threshold:.2%})"
    )
    return True


def step_publish(version: str, register: bool) -> bool:
    print("\n=== [4/4] PUBLISH ===")
    log_run(version=version, register=register)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end pipeline: prepare -> evaluate -> validate -> publish"
    )
    parser.add_argument("--version", default="candidate-v0.2", help="Model version")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Accuracy threshold")
    parser.add_argument("--register", action="store_true", help="Register model in MLflow Registry")
    args = parser.parse_args()

    if not step_prepare(EVAL_PATH):
        sys.exit(1)
    if not step_evaluate(args.version, args.threshold):
        sys.exit(1)
    if not step_validate(args.version, args.threshold):
        sys.exit(1)
    if not step_publish(args.version, register=args.register):
        sys.exit(1)

    print("\nPIPELINE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
