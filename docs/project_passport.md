# Паспорт проекта: Ticket Classifier

## 1. Задача, пользователь и вариант
- Задача: классификация обращений поддержки по классам billing, delivery, account, invalid.
- Пользователь: оператор / команда поддержки.
- Вариант: В (локальная ML-модель scikit-learn на CPU, версия candidate-v0.2, baseline baseline-v0.1).

## 2. Оценка и ошибки
- Eval: eval/eval_cases.jsonl (20 кейсов), метрика accuracy, порог 0.85 (85.00%).
- Результаты: baseline-v0.1 — 85.00% (17/20), PASSED; candidate-v0.2 — 85.00% (17/20), PASSED.
- Ошибки: в candidate-v0.2 исправлены eval_05 и eval_07, остались eval_10, eval_14, eval_17.

## 3. MLflow, Pipeline, Airflow, API и Docker
- MLflow: регистрация ticket-classifier (run_id=07fe21d54e214f6e914bd685ccee21f5, повтор run_id=632898b6391c4511a12f9cc85361678a).
- Pipeline и Airflow DAG: prepare -> evaluate -> validate -> publish (DAG ticket_classifier_pipeline); при пороге 0.90 publish блокируется (код 1).
- FastAPI, Docker, тесты и CI: app/api.py (/health, /version, /predict), Dockerfile, pytest -q (4 passed), .github/workflows/ci.yml.

## 4. Логи, откат и безопасность
- Логи: JSON-строки (request_id, model_version, status, latency_ms, input_len) без сырого текста и секретов.
- Откат: переключить MODEL_VERSION=baseline-v0.1 или откатить коммит, затем проверить /health и /predict.
- Безопасность: только учебные данные без ПДн и ключей; локальный запуск на CPU.
