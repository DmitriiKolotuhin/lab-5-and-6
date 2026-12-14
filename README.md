# Лабораторные работы №5–8

**ЛР №5.** GitHub Actions запускает Ruff, проверки данных из ЛР №2 и тесты предобработки при отправке изменений. Все 61 тест прошли.

**ЛР №6.** FastAPI проверяет входные данные через Pydantic. Модели оценивают стоимость поездки NYC Yellow Taxi и вероятность того, что она стоит $30 или больше. Docker-образ собран, API проверен в контейнере.

[Успешный запуск GitHub Actions](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48377090691)

## Запуск

Установить зависимости и запустить проверки.

```powershell
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

Запустить API.

```powershell
python -m uvicorn app.main:app --port 8000
```

Для запуска через Docker выполнить команды.

```powershell
docker build -t nyc-taxi-inference .
docker run --rm -p 127.0.0.1:8000:8000 nyc-taxi-inference
```

## Пример запроса

Открыть [страницу API](http://127.0.0.1:8000/docs) и отправить запрос через `POST /predict`.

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

## ЛР №7. Мониторинг

Сервис записывает успешные и ошибочные запросы в SQLite. Prometheus собирает метрики. Grafana показывает их на дашборде, а Evidently сравнивает последние успешные запросы с эталонной выборкой.

```powershell
docker compose up --build -d
python -m pip install -r requirements.txt
python -m scripts.send_taxi --count 300 --rate 20
```

- [Swagger](http://127.0.0.1:8000/docs)
- [Журнал запросов](http://127.0.0.1:8000/inference-logs)
- [Результат проверки сдвига](http://127.0.0.1:8000/monitoring/status)
- [HTML-отчёт Evidently](http://127.0.0.1:8000/monitoring/report)
- [Дашборд Grafana](http://127.0.0.1:3000/d/taxi-monitoring)
- [Prometheus](http://127.0.0.1:9090)

По умолчанию Evidently проверяет до 300 запросов каждые 30 секунд. Для проверки нужно минимум 100 наблюдений. Настройки окна, периода и порогов находятся в `compose.yaml`. Для эталона и демонстрации используются разные записи из строк 200 001–250 000 исходного CSV. Этот диапазон идёт после данных обучения.

Журнал и данные мониторинга хранятся в томах Docker. Для просмотра адресов на другом компьютере понадобится отдельная настройка доступа. Количество запросов в Prometheus считается с момента запуска API.

## ЛР №8. Сдвиги и переобучение

Отправить тестовые поездки. Для сценария с изменением стоимости генератор передаёт фактические цены через `POST /feedback`. Alertmanager отправляет предупреждения, а отдельный процесс обучает и сравнивает модели. Новая пара моделей загружается автоматически после успешной проверки.

```powershell
docker compose up --build -d
python -m pip install -r requirements.txt
python -m scripts.send_taxi --mode normal --feedback
python -m scripts.send_taxi --mode data-drift
python -m scripts.send_taxi --mode concept-drift
python -m scripts.send_taxi --mode invalid
```

Открыть [Alertmanager](http://127.0.0.1:9093), [показатели качества](http://127.0.0.1:8000/monitoring/quality) или [результаты обучения](http://127.0.0.1:8000/monitoring/training). Для отдельного сценария с изменением стоимости сначала отправить обычный поток и дождаться исчезновения предупреждения о сдвиге входных данных.

Для полной проверки использовать свежий стенд с пустыми томами. Запустить `python -m scripts.verify_lab8` и открыть папку `lab8-results`. Результаты экспериментов с изменённой стоимостью помечаются как `concept-drift`. Для этого эксперимента базой сравнения служат те же поездки до изменения цены. Для обычных данных используется контрольная выборка.
