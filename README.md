# NYC Yellow Taxi. Лабораторные работы №5 и №6

ЛР №5 проверяет качество данных поездок за январь 2015 года и функции предобработки. ЛР №6 предоставляет API для прогноза стоимости поездки (Ridge) и классификации поездок стоимостью от $30 (логистическая регрессия). Обе модели используют признаки и правила ЛР №4.

## Проверки и запуск

```powershell
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
python -m uvicorn app.main:app --port 8000
```

Команды предназначены для Python 3.11. GitHub Actions запускает Ruff, тесты данных, предобработки и API, затем собирает образ и проверяет контейнер при push и pull request.

Локальные тесты качества используют первые 600 записей исходного CSV. Проверки основаны на сохранённом блокноте ЛР №5. Материалы ЛР №2 по NYC Taxi не найдены. Совпадающие строки по выбранным столбцам сохраняются, поскольку эти столбцы не идентифицируют отдельную поездку.

## Модели

API загружает две обученные модели из `models/` при старте. Чтобы повторить обучение на первых 200 000 поездках, укажи путь к оригинальному CSV или ZIP с одним CSV внутри.

```powershell
python -m src.train "C:\path\yellow_tripdata_2015-01.csv"
```

Скрипт сохраняет два файла Joblib и `models/metrics.json` с результатами на тестовой выборке. Подготовка признаков общая для обучения и API. Для инференса датасет не требуется.

## Docker

```powershell
docker build -t nyc-taxi-inference .
docker run --rm -p 127.0.0.1:8000:8000 nyc-taxi-inference
```

| Маршрут | Назначение |
| --- | --- |
| `GET /` | Информация о сервисе |
| `GET /health` | Готовность обеих моделей, HTTP 503 при недоступности |
| `POST /predict` | Стоимость в долларах, вероятность и признак поездки от $30 |
| `GET /docs` | Swagger UI |
| `GET /redoc` | Документация API |

Пример запроса к `POST /predict`

```json
{
  "VendorID": 2,
  "tpep_pickup_datetime": "2015-01-15T19:05:39",
  "passenger_count": 1,
  "trip_distance": 1.59,
  "RateCodeID": 1,
  "pickup_longitude": -73.9939,
  "pickup_latitude": 40.7501,
  "dropoff_longitude": -73.9748,
  "dropoff_latitude": 40.7506
}
```

Фактический ответ контейнера для этого запроса

```json
{
  "predicted_total_usd": 10.977468008395249,
  "expensive_trip": false,
  "expensive_trip_probability": 0.004710276922451768,
  "expensive_trip_threshold_usd": 30.0
}
```

Время передаётся как местное время Нью-Йорка. Коды поставщика и тарифа, а также координаты допускают `null`. Например, `"trip_distance": "invalid"` вернёт HTTP 422.

При запущенном контейнере команда `python tests/smoke_api.py` проверяет API, документацию, корректный прогноз и ошибку валидации.

## Результаты CI

- [ЛР №5 — Ruff и 22 теста](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48371545873)
- [ЛР №6 — Ruff, 43 теста и проверка Docker-контейнера](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48372946127)
