import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"


def get(path):
    with urlopen(f"{BASE_URL}{path}", timeout=5) as response:
        return response.read()


def predict(payload):
    request = Request(
        f"{BASE_URL}/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    assert json.loads(get("/"))["service"] == "NYC Yellow Taxi Inference"
    assert json.loads(get("/health")) == {"status": "ok", "model_ready": True}
    assert b"Swagger UI" in get("/docs")
    assert b"ReDoc" in get("/redoc")
    payload = json.loads(get("/openapi.json"))["components"]["schemas"]["TaxiRequest"]["example"]
    status, prediction = predict(payload)
    assert status == 200, prediction
    assert 0.0 <= prediction["expensive_trip_probability"] <= 1.0
    assert isinstance(prediction["predicted_total_usd"], (int, float))
    assert isinstance(prediction["expensive_trip"], bool)
    assert prediction["expensive_trip_threshold_usd"] == 30.0
    print(json.dumps(prediction))
    status, error = predict({**payload, "trip_distance": "invalid"})
    assert status == 422, error
    assert error["detail"][0]["loc"] == ["body", "trip_distance"]
    print(f"{status} {json.dumps(error)}")


if __name__ == "__main__":
    main()
