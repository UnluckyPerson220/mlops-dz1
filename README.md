# Прогноз цены объявления

Это ДЗ1 и ДЗ2. Я предсказываю цену объявления (`price`) по району, типу жилья и числу гостей.

Данные читаю из Yandex Object Storage через boto3. Файл `prepared/listings.csv`. Руками его не скачиваю. Файл `prepared/train.csv` не использую.

## Данные и деление

Бакет `mlops26-course-bucket`. Объект `prepared/listings.csv`.

Один `listing_id` встречается на нескольких датах `snapshot_date`. В файле три даты: 2026-03-21, 2026-06-19 и 2026-09-17. Если делить по строкам, одно объявление попадет и в train, и в test. Поэтому `train_test_split` я вызываю по уникальным `listing_id`.

Параметры такие: `test_size=0.2`, `random_state=42`.

В тест кладу все строки выбранных объявлений. Ничего не выбрасываю. Пересечение id равно 0.

Получилось 20151 строка и 8986 объявлений. Train: 16127 строк и 7188 id. Test: 4024 строки и 1798 id.

Признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`, `snapshot_date`, `neighbourhood_cleansed`, `property_type`, `room_type`. Колонку `listing_id` в модель не подаю.

Пропуски есть в `bathrooms`, `bedrooms`, `beds` и `minimum_nights`. Числа заполняю медианой и масштабирую. Категории кодирую one-hot. Все это стоит в одном Pipeline и учится только на train. Цену учу через `log1p`. Прогноз возвращаю в обычных единицах.

Метрики на всем тесте:

| Прогноз | MAE | MedAE | RMSE | R2 |
| --- | ---: | ---: | ---: | ---: |
| Медиана train | 141.35 | 85.00 | 316.28 | -0.048 |
| Pipeline | 79.51 | 38.04 | 231.12 | 0.441 |

RMSE большой, потому что есть очень дорогие объявления. Эти строки я не удалял.

## Структура

- `01_training.ipynb`: чтение из S3, деление, обучение, метрики
- `02_pipeline.ipynb`: Pipeline, сохранение и загрузка `model.pkl`
- `03_mlflow.ipynb`: два запуска MLflow и сравнение метрик
- `train.py`: то же обучение для Docker
- `api.py`: FastAPI, `POST /predict`, без обучения
- `app.py`: Streamlit для CSV с предсказаниями
- `src/`: чтение, деление и сборка Pipeline
- `tests/`: pytest без S3 и без Docker
- `.github/workflows/tests.yml`: запуск pytest в GitHub Actions
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml`
- `examples/request.json`: пример запроса
- `examples/base_predictions.csv` и `examples/new_predictions.csv`: готовые прогнозы для Streamlit
- `.env.example`: имена переменных, без секретов

Локально модель пишется в `artifacts/model.pkl`. В Docker она попадает в volume `model_data`. В git этот файл не нужен. Папка `mlruns/` тоже не нужна в git.

## Настройка S3

Копирую `.env.example` в `.env` и вписываю ключи. В коде, ноутбуках, Dockerfile и `compose.yaml` ключей нет.

| Переменная | Назначение |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | ключ доступа |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |

`.env` есть в `.gitignore`. Compose берет переменные из `.env` и передает их в контейнер `train`. В образ они не попадают.

## Локальный запуск

Команды запускаю из корня проекта. Ноутбуки тоже открываю отсюда, иначе не найдется пакет `src`.

```powershell
python -m pip install -r requirements.txt
python train.py
```

Сначала `01_training.ipynb`, потом `02_pipeline.ipynb`, потом `03_mlflow.ipynb`. Ячейки идут сверху вниз. Между ними ничего качать не нужно.

API без Docker, после `python train.py`:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## Docker Compose

Нужен запущенный Docker Desktop. Из корня проекта:

```powershell
docker compose up --build
```

Сервис `train` читает CSV, учит модель и сохраняет `model.pkl` в volume `model_data`. Контейнер заканчивается с кодом 0. Потом стартует `api`. У него `depends_on` с условием `service_completed_successfully`. API читает ту же модель и слушает порт 8000. Сам он не обучается.

Проверка:

```powershell
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary "@examples/request.json"
```

Для квартиры в Kensington and Chelsea на дату 2026-09-17 ответ такой:

```json
{"predicted_price": 220.5}
```

Документация запроса: http://localhost:8000/docs

Остановка:

```powershell
docker compose down
```

## MLflow

Ноутбук `03_mlflow.ipynb` пишет эксперименты локально в `mlruns/`. Отдельный сервер не нужен. Я делаю два запуска с разными параметрами модели. В каждом запуске логирую параметры, метрики на test и сам Pipeline. Потом сравниваю запуски через `mlflow.search_runs()`.

## Тесты

Тесты лежат в `tests/`. Они не ходят в S3, не поднимают Docker и не учат полную модель.

```powershell
python -m pytest
```

GitHub Actions ставит зависимости и запускает ту же команду. Секреты S3 для workflow не нужны.

## Streamlit

```powershell
streamlit run app.py
```

Приложение открывается на http://localhost:8501. Можно взять готовые файлы `examples/base_predictions.csv` и `examples/new_predictions.csv`. Можно загрузить свои CSV. В файле должна быть колонка `predicted_price`. На экране видно число объектов, статистики, гистограммы и сравнение двух выборок.
