# Лабораторные работы №5 и №6

**ЛР №5.** GitHub Actions запускает Ruff, проверки данных из ЛР №2 и тесты предобработки при отправке изменений. Все 61 тест прошли.

**ЛР №6.** FastAPI проверяет входные данные через Pydantic. Модели оценивают стоимость поездки NYC Yellow Taxi и вероятность того, что она стоит $30 или больше. Docker-образ собран, API проверен в контейнере.

[Успешный запуск GitHub Actions](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48377090691)

## Запуск

Установи зависимости и запусти проверки.

```powershell
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

Запусти API.

```powershell
python -m uvicorn app.main:app --port 8000
```

Для запуска через Docker выполни команды.

```powershell
docker build -t nyc-taxi-inference .
docker run --rm -p 127.0.0.1:8000:8000 nyc-taxi-inference
```

## Пример запроса

Открой [страницу API](http://127.0.0.1:8000/docs) и отправь запрос через `POST /predict`.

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

Ответ API

```json
{
  "predicted_total_usd": 10.977468008395249,
  "expensive_trip": false,
  "expensive_trip_probability": 0.004710276922451768,
  "expensive_trip_threshold_usd": 30.0
}
```
