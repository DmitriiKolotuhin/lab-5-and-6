# NYC Yellow Taxi. �������� ࠡ��� �5 � �6

�� �5 �஢���� ����⢮ ������ ������� �� ﭢ��� 2015 ���� � �㭪樨 �।��ࠡ�⪨. �� �6 �।��⠢��� API ��� �ண���� �⮨���� ������� (Ridge) � �����䨪�樨 ������� �⮨������ �� $30 (�������᪠� ॣ����). ��� ������ �ᯮ����� �ਧ���� � �ࠢ��� �� �4.

## �஢�ન � �����

```powershell
python -m pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
python -m uvicorn app.main:app --port 8000
```

������� �।�����祭� ��� Python 3.11. GitHub Actions ����᪠�� Ruff, ���� ������, �।��ࠡ�⪨ � API, ��⥬ ᮡ�ࠥ� ��ࠧ � �஢���� ���⥩��� �� push � pull request.

������� ���� ����⢠ �ᯮ����� ���� 600 ����ᥩ ��室���� CSV. �஢�ન �᭮���� �� ��࠭񭭮� ������� �� �5. ���ਠ�� �� �2 �� NYC Taxi �� �������. ��������騥 ��ப� �� ��࠭�� �⮫�栬 ��࠭�����, ��᪮��� �� �⮫��� �� ����������� �⤥���� �������.

## ������

API ����㦠�� ��� ���祭�� ������ �� `models/` �� ����. �⮡� ������� ���祭�� �� ����� 200 000 ��������, 㪠�� ���� � �ਣ����쭮�� CSV ��� ZIP � ����� CSV �����.

```powershell
python -m src.train "C:\path\yellow_tripdata_2015-01.csv"
```

��ਯ� ��࠭�� ��� 䠩�� Joblib � `models/metrics.json` � १���⠬� �� ��⮢�� �롮થ. �����⮢�� �ਧ����� ���� ��� ���祭�� � API. ��� ���७� ����� �� �ॡ����.

## Docker

```powershell
docker build -t nyc-taxi-inference .
docker run --rm -p 127.0.0.1:8000:8000 nyc-taxi-inference
```

| ������� | �����祭�� |
| --- | --- |
| `GET /` | ���ଠ�� � �ࢨ� |
| `GET /health` | ��⮢����� ����� �������, HTTP 503 �� ������㯭��� |
| `POST /predict` | �⮨����� � �������, ����⭮��� � �ਧ��� ������� �� $30 |
| `GET /docs` | Swagger UI |
| `GET /redoc` | ���㬥���� API |

�ਬ�� ����� � `POST /predict`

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

�६� ��।����� ��� ���⭮� �६� ���-��ઠ. ���� ���⠢騪� � ���, � ⠪�� ���न���� ����᪠�� `null`. ���ਬ��, `"trip_distance": "invalid"` ����� HTTP 422.

�� ����饭��� ���⥩��� ������� `python tests/smoke_api.py` �஢���� API, ���㬥����, ���४�� �ண��� � �訡�� ������樨.

## Результаты CI

- [ЛР №5 — Ruff и 22 теста](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48371545873)
- [ЛР №6 — Ruff, 43 теста и проверка Docker-контейнера](https://github.com/DmitriiKolotuhin/lab-5-and-6/actions/runs/48372946127)
