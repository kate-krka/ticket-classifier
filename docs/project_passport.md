# Паспорт проекта: Ticket Classifier

## 1. Задача, пользователь и вариант реализации

- **Задача:** автоматическая классификация входящих обращений службы поддержки по четырем категориям: `billing`, `delivery`, `account`, `invalid`.
- **Целевой пользователь:** команда поддержки и операторы первой линии, которым нужна быстрая маршрутизация запросов и отсеивание невалидного ввода.
- **Вариант реализации:** путь В — компактная локальная ML-модель на CPU (`scikit-learn`: `TfidfVectorizer` + `LogisticRegression`) без платных внешних API и GPU.
- **Актуальная версия модели:** `candidate-v0.2` (базовая версия: `baseline-v0.1`).

## 2. Версии, данные и воспроизводимость

- **Репозиторий и ветка:** `kate-krka/ticket-classifier`, ветка `main`.
- **Оценочный набор:** `eval/eval_cases.jsonl` (20 кейсов типов `normal`, `edge`, `invalid`, кодировка UTF-8).
- **Сравнение признаков и обучающих данных:**
  - `baseline-v0.1` — униграммы `(1, 1)`, `train_size=18`.
  - `candidate-v0.2` — униграммы и биграммы `(1, 2)`, `train_size=28`.
- **Артефакты оценки:** JSON-отчеты сохраняются в `artifacts/eval_<version>.json`.
- **Зависимости и окружение:** прямые зависимости перечислены в `requirements.txt` (совместимость с Python 3.11 в CI); пример конфигурации переменных окружения без секретов находится в `.env.example` (`.env`, локальные БД `mlflow.db` и рантайм-логи `artifacts/api_requests.jsonl` исключены через `.gitignore`).

## 3. Оценка качества, quality gate и разбор ошибок

- **Главная метрика:** `accuracy` на наборе `eval/eval_cases.jsonl`.
- **Порог выпуска (quality gate):** `0.85` (85.00%).
- **Результаты прогонов:**
  - `baseline-v0.1` — `85.00%` (`17/20`), статус `PASSED`.
  - `candidate-v0.2` — `85.00%` (`17/20`), статус `PASSED`.
- **Разбор ошибок:**
  - В `baseline-v0.1` ошибочными были `eval_05` (`billing -> delivery` из-за слова «курьер»), `eval_07` (`delivery -> account`) и `eval_17` (`invalid -> account`).
  - В `candidate-v0.2` исправлены `eval_05` и `eval_07`, но сохраняются ошибки на `eval_10` (`delivery -> billing`), `eval_14` (`account -> delivery`) и `eval_17` (`invalid -> delivery`).

## 4. MLflow, Pipeline и Airflow

- **MLflow:** логирование параметров, метрик, тегов, артефакта оценки и регистрация модели `ticket-classifier` (`run_id=07fe21d54e214f6e914bd685ccee21f5` и контрольный повторный прогон `run_id=632898b6391c4511a12f9cc85361678a`).
- **Сквозной пайплайн (`pipeline/run_pipeline.py`):** этапы `prepare -> evaluate -> validate -> publish`.
- **Блокировка и повтор:** при `--threshold 0.90` этап `evaluate` возвращает `FAILED` и код выхода `1`, этап `publish` не запускается; повторный запуск с `--threshold 0.85` проходит штатно и не портит сохранённые артефакты.
- **Airflow DAG (`dags/ticket_classifier_dag.py`):** DAG `ticket_classifier_pipeline` с зависимостями `prepare >> evaluate >> validate >> publish`.

## 5. FastAPI, Docker, тесты и CI

- **HTTP-сервис (`app/api.py`):**
  - `GET /health` — проверка доступности и активной версии модели.
  - `GET /version` — метаданные версии модели, классификатора и список поддерживаемых категорий.
  - `POST /predict` — классификация обращения с возвратом `request_id`, `model_version`, `category`, `confidence`, `is_invalid`, `latency_ms`. Пустой или пробельный ввод отклоняется со статусом `400` до вызова модели.
- **Docker:** `Dockerfile` на базе `python:3.11-slim` (порт `8000`, запуск `uvicorn app.api:app`). Локально собран образ `ticket-classifier:v0.2` и пройден smoke-test `/health`, `/version` и `POST /predict` на порту `8001:8000` (при передаче тела запроса в UTF-8 ответ для тестового запроса по доставке: `category: delivery`, `is_invalid: False`).
- **Автотесты (`tests/test_pipeline_and_api.py`):** `pytest -q` (4/4 passed) — проверка `/health`, `/version`, успешного `/predict`, отклонения пустого ввода (`400`) и логики quality gate (`0.85` / `0.90`).
- **CI (`.github/workflows/ci.yml`):** GitHub Actions на Python 3.11 автоматически выполняет установку зависимостей из `requirements.txt`, проверку структуры Airflow DAG, `pytest -q` и проверку quality gate (`0.85` и `0.90`). Последний прогон CI в ветке `main` прошёл успешно.

## 6. Мониторинг, откат (rollback), ресурсы и безопасность

- **Логирование:** структурированные JSON-записи по каждому запросу (`request_id`, `model_version`, `status`, `category`, `is_invalid`, `input_len`, `latency_ms`) выводятся в `stdout` и сохраняются в `artifacts/api_requests.jsonl`. Сырой текст пользовательских обращений, ПДн и секреты в логи не попадают.
- **Сценарий отката (rollback):** переключить переменную окружения `MODEL_VERSION=baseline-v0.1` (или вернуть предыдущий коммит/тег), перезапустить сервис или контейнер и повторить smoke-test `/health` и `/predict`.
- **Ресурсы и ограничения:** работа выполняется на CPU без платных API и GPU; используются только учебные данные без ПДн и секретов. Ограничения модели связаны с компактным оценочным набором (20 кейсов), чувствительностью TF-IDF к лексическим пересечениям (`eval_10`, `eval_14`) и эвристическим фильтром `invalid` (`eval_17`). На Windows Airflow официально предназначен для WSL2/Linux-окружений, поэтому локально проверяются структура DAG и последовательный запуск шагов пайплайна.