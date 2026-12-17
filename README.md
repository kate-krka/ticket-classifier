# Ticket Classifier (MLOps Pipeline)

Локальный классификатор обращений службы поддержки по четырем категориям (`billing`, `delivery`, `account`, `invalid`) на базе `scikit-learn` (`TfidfVectorizer` + `LogisticRegression`) с полным контуром воспроизводимости: версионированный eval-набор, quality gate (`accuracy >= 0.85`), логирование экспериментов и регистрация модели в `MLflow`, оркестрация в `Airflow`, HTTP-сервис на `FastAPI`, контейнеризация в `Docker`, автотесты (`pytest`) и `GitHub Actions CI`.

- **Выбранный вариант:** путь В — компактная локальная ML-модель на CPU без платных внешних API и GPU.
- **Текущая версия модели:** `candidate-v0.2` (базовая версия: `baseline-v0.1`).
- **Целевая метрика и порог:** `accuracy >= 0.85` (85.00%) на наборе `eval/eval_cases.jsonl`.

## Категории обращений

- `billing` — оплата заказов, списания, чеки, возвраты средств и компенсации стоимости.
- `delivery` — статус и трекинг отправления, сроки доставки, работа курьера, пересортица при доставке.
- `account` — доступ к учётной записи, смена/сброс пароля, вход по коду, данные профиля и удаление аккаунта.
- `invalid` — пустые или пробельне строки, бессмысленный набор символов и ввод без осмысленного текста.

## Архитектура и состав репозитория

Пайплайн выстроен по последовательности этапов `prepare -> evaluate -> validate -> publish`:

- `app/model.py` — проверка невалидного ввода (`is_invalid_text`) и классификатор (`TicketClassifier`).
- `app/api.py` — сервис `FastAPI` (`GET /health`, `GET /version`, `POST /predict`) с валидацией ввода, обработкой пустых запросов (`400` без вызова модели) и структурированным JSON-логированием.
- `eval/eval_cases.jsonl` — версионированный оценочный набор из 20 кейсов (`normal`, `edge`, `invalid`, кодировка UTF-8).
- `pipeline/evaluate.py` — расчет `accuracy`, разбор ошибок по кейсам, проверка порога quality gate и сохранение отчета в `artifacts/`.
- `pipeline/log_mlflow.py` — запись параметров, метрик, тегов, артефакта оценки в `MLflow` и регистрация модели.
- `pipeline/run_pipeline.py` — сквозной запуск этапов `prepare -> evaluate -> validate -> publish`.
- `dags/ticket_classifier_dag.py` — DAG `ticket_classifier_pipeline` с явными зависимостями задач.
- `tests/test_pipeline_and_api.py` — автотесты эндпоинтов API, обработки пустого ввода и логики quality gate (`pytest`).
- `artifacts/` — JSON-отчеты запусков оценки (`artifacts/api_requests.jsonl` исключен из Git через `.gitignore`).
- `docs/project_passport.md` — паспорт проекта: постановка задачи, версии, метрики, разбор ошибок, эксплуатация, логирование и откат.
- `Dockerfile` — сборка контейнера сервиса на базе `python:3.11-slim` (порт `8000`, запуск `uvicorn app.api:app`).
- `.github/workflows/ci.yml` — автоматический CI в GitHub Actions (проверка структуры DAG, `pytest`, проверка quality gate).
- `.env.example` — шаблон переменных окружения без секретов (`.env` и локальные БД MLflow исключены через `.gitignore`).
- `requirements.txt` — прямые зависимости проекта (совместимые с Python 3.11 в CI).

## Быстрый старт

1. Клонируйте репозиторий, создайте и активируйте виртуальное окружение, затем установите зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. При необходимости скопируйте `.env.example` в `.env`:

```powershell
Copy-Item .env.example .env
```

## Оценка качества, quality gate и пайплайн

Сравнение версий и запуск сквозного пайплайна:

```powershell
# Оценка базовой и кандидатной версий
python pipeline/evaluate.py --version baseline-v0.1
python pipeline/evaluate.py --version candidate-v0.2

# Проход quality gate при пороге 0.85 и публикация/регистрация в MLflow
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.85 --register

# Проверка блокировки при пороге 0.90 (ожидается FAILED и код выхода 1, publish не выполняется)
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.90 --register
$LASTEXITCODE
```

Повторный запуск с `--threshold 0.85` после блокировки корректно проходит без повреждения сохраненных артефактов.

## MLflow и Airflow

```powershell
# Запуск интерфейса MLflow для просмотра экспериментов, метрик, артефактов и зарегистрированных моделей
mlflow ui

# Проверка структуры DAG ticket_classifier_pipeline и связей задач
python -c "import sys; sys.path.insert(0, 'dags'); import ticket_classifier_dag as m; print(m.dag.dag_id, {t.task_id: list(t.downstream_task_ids) for t in m.dag.tasks})"
```

## FastAPI-сервис и логирование

Запуск сервиса локально:

```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Доступные эндпоинты:
- `GET /health` — проверка состояния сервиса и активной версии модели.
- `GET /version` — метаданные версии модели, классификатора и поддерживаемые категории.
- `POST /predict` — классификация обращения. Возвращает `request_id`, `model_version`, `category`, `confidence`, `is_invalid`, `latency_ms`. Пустой или пробельный текст отклоняется со статусом `400` до вызова модели.

Пример запроса из PowerShell с явной кодировкой UTF-8:

```powershell
$json = '{"text": "Где мой заказ и когда приедет курьер?"}'
$bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json; charset=utf-8" -Body $bytes
```

По каждому запросу формируется JSON-запись (`request_id`, `model_version`, `status`, `category`, `is_invalid`, `input_len`, `latency_ms`) в `stdout` и в `artifacts/api_requests.jsonl`. Сырой текст пользовательских обращений, персональные данные и секреты в логи не записываются.

## Тесты и CI

Локальный запуск автотестов:

```powershell
pytest -q
```

Тесты проверяют `/health`, `/version`, успешный `POST /predict`, отклонение пустого ввода (`400`) и поведение quality gate при пороговых значениях `0.85` и `0.90`.

В GitHub Actions (`.github/workflows/ci.yml`) на Python 3.11 при событиях `push` и `pull_request` автоматически выполняются установка зависимостей из `requirements.txt`, проверка структуры Airflow DAG, запуск `pytest -q` и проверка quality gate (`0.85` и `0.90`).

## Docker и smoke-test

Сборка образа и запуск контейнера (при занятом порту `8000` на хосте можно пробросить свободный порт, например `8001:8000`):

```powershell
docker build -t ticket-classifier:v0.2 .
docker run -d --name ticket-api -p 8001:8000 -e MODEL_VERSION=candidate-v0.2 ticket-classifier:v0.2
curl.exe http://localhost:8001/health
curl.exe http://localhost:8001/version
docker logs ticket-api --tail 10
docker rm -f ticket-api
```

Образ `ticket-classifier:v0.2` собран и проверен smoke-тестами эндпоинтов `/health`, `/version` и `POST /predict` (с передачей тела запроса в UTF-8).

## Откат (rollback), безопасность и ограничения

- **Откат:** задать `MODEL_VERSION=baseline-v0.1` (или откатить ветку/тег/коммит), перезапустить сервис или контейнер и выполнить smoke-test `/health` и `/predict`.
- **Безопасность и ресурсы:** модель работает локально на CPU без обращения к внешним платным сервисам и GPU; используются только учебные данные без ПДн и секретов в коде или репозитории.
- **Ограничения:** компактный оценочный набор (20 кейсов), чувствительность TF-IDF к пересечениям лексики между классами (`eval_10`, `eval_14`) и эвристическая проверка `invalid` (`eval_17`). На Windows Airflow официально предназначен для WSL2/Linux-окружений, поэтому локально проверяются структура DAG и последовательное выполнение шагов пайплайна.