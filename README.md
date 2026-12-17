# Ticket Classifier (MLOps Pipeline)

Локальный классификатор обращений службы поддержки (billing, delivery, account, invalid) на scikit-learn (TfidfVectorizer + LogisticRegression).

- Вариант: В (локальная ML-модель на CPU, версия candidate-v0.2, baseline baseline-v0.1).
- Quality gate: accuracy >= 0.85 (85.00%).

## Категории и структура

- Категории: billing (оплата, списания, возвраты), delivery (заказ, доставка, курьер), account (доступ, пароль, профиль), invalid (пустой/бессмысленный ввод).
- Код и пайплайн: app/model.py, app/api.py, pipeline/evaluate.py, pipeline/log_mlflow.py, pipeline/run_pipeline.py, dags/ticket_classifier_dag.py.
- Данные, тесты и документация: eval/eval_cases.jsonl, artifacts/, tests/test_pipeline_and_api.py, docs/project_passport.md, Dockerfile, .github/workflows/ci.yml.

## Запуск, тесты и Docker

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.85 --register
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.90 --register
uvicorn app.api:app --host 0.0.0.0 --port 8000
pytest -q
docker build -t ticket-classifier:v0.2 .
docker run -d --name ticket-api -p 8001:8000 -e MODEL_VERSION=candidate-v0.2 ticket-classifier:v0.2
```

- Образ ticket-classifier:v0.2 собран, проверены /health, /version и POST /predict (корректная передача UTF-8 в теле запроса).

## Откат и ограничения

- Откат: переключить MODEL_VERSION=baseline-v0.1 или откатить коммит/тег, затем проверить /health и /predict.
- Ограничения: небольшой eval-набор (20 кейсов), работа на CPU, на Windows Airflow проверяется через структуру DAG и запуск шагов пайплайна.
