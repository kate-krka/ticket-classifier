# Ticket Classifier (MLOps Pipeline)

Автоматический классификатор обращений поддержки на базе scikit-learn (TfidfVectorizer + LogisticRegression) с предварительной проверкой некорректного/мусорного ввода, сохранением JSON-отчётов, трекингом экспериментов в MLflow и сквозным пайплайном prepare -> evaluate -> validate -> publish.

## Категории запросов

- illing — оплата, списания, чеки, возвраты и компенсации стоимости.
- delivery — статус и трекинг посылки, сроки доставки, работа курьера, повреждения/пересортица при доставке.
- ccount — доступ к аккаунту, пароли, вход по SMS/коду, профиль, настройки и удаление учётной записи.
- invalid — пустые строки, бессмысленный набор символов/клавиатурный мусор или запросы без осмысленного текста.

## Структура проекта

- pp/model.py — предобработка/фильтр невалидного ввода (is_invalid_text) и классификатор (TicketClassifier) с поддержкой версий aseline-v0.1 и candidate-v0.2.
- eval/eval_cases.jsonl — тестовый/оценочный набор из 20 размеченных кейсов (
ormal, edge, invalid).
- pipeline/evaluate.py — расчёт ccuracy, вывод ошибок, проверка quality gate и сохранение отчёта в rtifacts/eval_<version>.json.
- pipeline/log_mlflow.py — запись параметров, метрик, тегов, JSON-отчёта в MLflow и регистрация модели в Model Registry.
- pipeline/run_pipeline.py — сквозной запуск этапов prepare -> evaluate -> validate -> publish.
- rtifacts/ — JSON-отчёты запусков оценки.
- docs/project_passport.md — паспорт проекта, разбор ошибок и метрик.

## Быстрый старт

1. Активируйте виртуальное окружение .venv и установите зависимости:

`powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
`

2. Запустите оценку отдельных версий:

`powershell
python pipeline/evaluate.py --version baseline-v0.1
python pipeline/evaluate.py --version candidate-v0.2
`

3. Запустите сквозной пайплайн с регистрацией модели в MLflow:

`powershell
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.85 --register
`

4. Проверка блокировки при непрохождении quality gate (ожидается код выхода 1 и остановка до publish):

`powershell
python pipeline/run_pipeline.py --version candidate-v0.2 --threshold 0.90 --register
0
`

5. Просмотр экспериментов и зарегистрированных моделей в MLflow UI:

`powershell
mlflow ui
`
