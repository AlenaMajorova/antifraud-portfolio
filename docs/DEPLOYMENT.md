# Запуск и проверка

## 1. Публичная версия: просмотр сохранённых экспериментов

Запустите `./run_public_mlflow.command` после установки `requirements-mlflow.txt` в `.venv-mlflow`. По умолчанию UI доступен на порту 5003. Скрипт импортирует 152 записи из `results/public_history.json` (6 экспериментов, агрегаты и история обучения). Повторный запуск пропускает завершённый неизменённый импорт. В этой базе нет обученной модели.

Проверка формата снимка без MLflow:

```bash
python3.11 src/import_public_history.py --dry-run
```

## 2. Автоматические тесты без весов и транзакций

```bash
python3.11 -m venv .venv-api
.venv-api/bin/python -m pip install -r requirements-api.txt
.venv-api/bin/python -m unittest discover -s tests -v
```

Контракт API проверяется с тестовой моделью-заглушкой, отдельно проверяются целостность bundle, ранжирование и публичный снимок экспериментов. Тесты с реальными историческими прогнозами и весами по умолчанию пропущены. Полный локальный набор ранее прошёл 29 тестов. Чтобы запустить их при наличии всех исходных локальных артефактов, задайте `RUN_FULL_ARTIFACT_TESTS=1`.

## 3. Полная модель (требует разрешённых локальных артефактов)

Датасет IEEE-CIS Fraud Detection нужно получать самостоятельно из легитимного источника с соблюдением его условий. Ноутбуки показывают исследовательский пайплайн, некоторые ранние стадии использовали Kaggle. Это не полностью самодостаточный training pipeline для чистого клона: для поздних этапов нужны подготовленные признаки и результаты предыдущих стадий.

Для воспроизведения именно зафиксированной версии 1 понадобятся исходные локальные артефакты проекта, в частности:

- `artifacts/01-eda/transactions.parquet` — подготовленные транзакции;
- `artifacts/02-tabular_baseline/baseline_config.json` и `lightgbm.txt`;
- `artifacts/publication/repeats/cat_42.cbm` и `cat_42.parquet`;
- сохранённые прогнозы validation/test в `artifacts/повторная_оценка/тест/`;
- `artifacts/publication/tables/seed_metrics.csv` и остальные локальные таблицы/конфигурации, используемые импортёром оригинальных экспериментов.

Все эти файлы исключены из Git; не заменяйте их произвольными заглушками, если хотите подтвердить численное совпадение с опубликованным отчётом. Публичный снимок метрик не содержит моделей или сырых записей.

При наличии полного рабочего каталога подготовьте Python 3.11 с зависимостями `requirements.txt` и отдельное MLflow/serving окружение `requirements-api.txt`. Укажите `MLFLOW_PYTHON` на интерпретатор serving окружения (либо используйте `.venv-mlflow` с нужными зависимостями).

```bash
# Повторная проверка сохранённых оценок
.venv/bin/python src/verify_ensemble.py

# Оригинальный tracking store + проверенная регистрация
./run_mlflow.command --import-only
./register_candidate.command
./export_candidate.command
```

Последняя команда формирует `deployment/bundle` — переносимый MLflow model bundle с контрольными суммами. Поскольку в нём содержатся веса, конфигурация и сведения о происхождении, не публикуйте его без проверки условий использования.

### Отдельный CPU-контейнер

```bash
docker build -t antifraud-api:1 .
docker run --rm --name antifraud-api-v1 -p 127.0.0.1:8001:8000 antifraud-api:1
```

Демо: http://127.0.0.1:8001/demo. Эта сборка требует экспортированного bundle.

### Docker Compose с Model Registry

```bash
docker compose up -d --build --wait mlflow
./seed_compose.command
docker compose up -d --build --wait api
curl -fsS http://127.0.0.1:8002/ready
```

MLflow: http://127.0.0.1:5002. API: http://127.0.0.1:8002/demo.

Инициализатор импортирует оригинальную историю и модель из локальных артефактов, сверяет хеши и регистрирует копию модели в новом Registry. API получает её через HTTP-прокси, а не из локального файла. В `/ready` ожидаются `model_source=registry` и `model_version=1`.

Сравнение 32 исторических операций (требуются локальные данные):

```bash
API_URL=http://127.0.0.1:8002 \
API_REPORT=artifacts/deployment/compose_verification.json \
.venv/bin/python src/verify_api.py
```

Результаты выполненной ранее проверки приведены в [verification_summary.json](../results/verification_summary.json). Контейнеры привязаны к loopback, без полноценной промышленной защиты/HA. Остановить Compose можно командой `docker compose down`; volume сохраняет историю.

## API-контракт

| Endpoint | Назначение |
|---|---|
| GET /health | Liveness |
| GET /ready | Готовность модели |
| GET /schema | Точный набор входных полей и синтетический пример |
| POST /predict | 1–256 операций, три оценки риска |
| GET /demo | Локальный интерфейс для ручного запроса |

Все 432 подготовленных поля обязательны, пропуск передаётся как null. Бюджет top-1% применяется отдельно к полному окну операций, а не к каждому HTTP-запросу.
