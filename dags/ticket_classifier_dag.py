from pathlib import Path
import sys
from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.evaluate import EVAL_PATH, THRESHOLD
from pipeline.run_pipeline import step_evaluate, step_prepare, step_publish, step_validate


def _prepare_task(**context) -> None:
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    eval_file = Path(conf.get("eval_path", EVAL_PATH))
    if not step_prepare(eval_file):
        raise RuntimeError(f"Prepare step failed for {eval_file}")


def _evaluate_task(**context) -> None:
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    version = str(conf.get("version", "candidate-v0.2"))
    threshold = float(conf.get("threshold", THRESHOLD))
    if not step_evaluate(version=version, threshold=threshold):
        raise RuntimeError(f"Evaluate step failed for version={version}, threshold={threshold}")


def _validate_task(**context) -> None:
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    version = str(conf.get("version", "candidate-v0.2"))
    threshold = float(conf.get("threshold", THRESHOLD))
    if not step_validate(version=version, threshold=threshold):
        raise RuntimeError(f"Validate step failed for version={version}, threshold={threshold}")


def _publish_task(**context) -> None:
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    version = str(conf.get("version", "candidate-v0.2"))
    register = bool(conf.get("register", False))
    step_publish(version=version, register=register)


default_args = {
    "owner": "mlops-student",
    "retries": 1,
    "retry_delay": timedelta(seconds=10),
}

with DAG(
    dag_id="ticket_classifier_pipeline",
    default_args=default_args,
    description="Prepare, evaluate, validate quality gate, and publish ticket classifier",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "ticket-classifier", "path-c"],
) as dag:
    prepare = PythonOperator(task_id="prepare", python_callable=_prepare_task)
    evaluate = PythonOperator(task_id="evaluate", python_callable=_evaluate_task)
    validate = PythonOperator(task_id="validate", python_callable=_validate_task)
    publish = PythonOperator(task_id="publish", python_callable=_publish_task)

    prepare >> evaluate >> validate >> publish
