# Ticket Classifier (MLOps Pipeline)

Классификатор обращений поддержки (billing, delivery, account, invalid) на scikit-learn (вариант В, CPU, candidate-v0.2).

## Запуск
- Пайплайн: python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.85 --register
- Блокировка: python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.90 --register
- MLflow UI: mlflow ui
- FastAPI: uvicorn app.api:app --host 0.0.0.0 --port 8000
- Тесты: pytest -q
- Docker: docker build -t ticket-classifier:v0.2 .

## Откат и ограничения
- Откат: MODEL_VERSION=baseline-v0.1 или откат коммита, затем проверить /health и /predict.
- Ограничения: 20 eval-кейсов, CPU, на Windows Airflow проверяется через структуру DAG и шаги пайплайна.
