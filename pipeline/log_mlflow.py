import argparse
import json
import subprocess
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import TicketClassifier

EXPERIMENT_NAME = "ticket-classification"
REGISTERED_MODEL_NAME = "ticket-classifier"


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def log_run(version: str, register: bool = False) -> None:
    report_path = Path("artifacts") / f"eval_{version}.json"
    if not report_path.exists():
        print(f"ERROR: Report not found: {report_path}. Run evaluate.py first.")
        sys.exit(1)

    with report_path.open("r", encoding="utf-8-sig") as f:
        report = json.load(f)

    # Обучаем модель так же, как при оценке, чтобы сохранить артефакт модели
    model = TicketClassifier(version=version)
    model.fit()

    mlflow.set_experiment(EXPERIMENT_NAME)
    git_commit = get_git_commit()

    with mlflow.start_run(run_name=version) as run:
        mlflow.log_params({
            "model_version": version,
            "ngram_min": report["ngram_range"][0],
            "ngram_max": report["ngram_range"][1],
            "train_size": report["train_size"],
            "threshold": report["threshold"],
        })

        mlflow.log_metrics({
            "accuracy": float(report["accuracy"]),
            "correct_cases": float(report["correct_cases"]),
            "total_cases": float(report["total_cases"]),
            "errors_count": float(len(report["errors"])),
        })

        mlflow.set_tags({
            "model_version": version,
            "eval_file": report["eval_file"],
            "quality_gate": report["quality_gate"],
            "git_commit": git_commit,
        })

        mlflow.log_artifact(str(report_path), artifact_path="eval_reports")

        if register:
            if report["quality_gate"] != "PASSED":
                print(f"Skip registration for {version}: quality_gate={report['quality_gate']}")
            else:
                mlflow.sklearn.log_model(
                    sk_model=model.pipeline,
                    artifact_path="model",
                    registered_model_name=REGISTERED_MODEL_NAME,
                )
                print(f"Model '{REGISTERED_MODEL_NAME}' logged & registered from run_id={run.info.run_id}")

        print(f"Logged run '{version}' | run_id={run.info.run_id} | accuracy={report['accuracy']:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Log evaluation results to MLflow.")
    parser.add_argument("--version", required=True, help="Version name matching artifacts/eval_<version>.json")
    parser.add_argument("--register", action="store_true", help="Register model in MLflow Registry if gate passed")
    args = parser.parse_args()
    log_run(args.version, register=args.register)


if __name__ == "__main__":
    main()
