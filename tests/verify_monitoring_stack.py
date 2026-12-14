import json
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import smoke_api

PROMETHEUS = "http://127.0.0.1:9090"
GRAFANA = "http://127.0.0.1:3000"


def read_json(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def wait_for(check, seconds=100):
    deadline = time.monotonic() + seconds
    detail = None
    while time.monotonic() < deadline:
        try:
            if value := check():
                return value
        except (OSError, ValueError) as error:
            detail = str(error)
        time.sleep(2)
    raise AssertionError(f"Timed out checking {check.__name__}: {detail}")


def prometheus_value(query, url=PROMETHEUS + "/api/v1/query"):
    payload = read_json(url + "?" + urlencode({"query": query}))
    rows = payload["data"]["result"]
    return float(rows[0]["value"][1]) if rows else None


def drift_result():
    status = json.loads(smoke_api.get("/monitoring/status"))
    if status["status"] in {"ready", "partial"} and status["window_size"] == 300:
        return status
    return None


def main():
    smoke_api.main()
    status = wait_for(drift_result)
    assert status["window_size"] == 300 and status["checked_at"] > 0
    assert len(status["columns"]) == 12 and status["status"] == "ready"
    report = smoke_api.get("/monitoring/report")
    assert b"<html" in report[:500].lower()
    logs = json.loads(smoke_api.get("/inference-logs?limit=500"))["records"]
    assert len(logs) >= 302
    assert {row["http_status"] for row in logs} == {200, 422}
    assert wait_for(lambda: prometheus_value('up{job="taxi"}')) == 1
    assert wait_for(lambda: prometheus_value("taxi_window_size") == 300)
    assert wait_for(lambda: prometheus_value('taxi_requests_total{outcome="error"}') == 1)
    assert wait_for(lambda: prometheus_value("taxi_mean_fare_usd")) > 0
    dashboard = wait_for(lambda: read_json(GRAFANA + "/api/dashboards/uid/taxi-monitoring"))
    board = dashboard["dashboard"]
    assert board["title"] == "Мониторинг поездок NYC Yellow Taxi"
    assert all("\ufffd" not in panel["title"] for panel in board["panels"])
    assert len(board["panels"]) >= 13
    proxy = GRAFANA + "/api/datasources/proxy/uid/taxi-prometheus/api/v1/query"
    assert wait_for(lambda: prometheus_value("taxi_window_size", proxy) == 300)
    print("Drift:", status["drift_detected"], "Share:", status["drift_share"])
    print("Rows:", len(logs), "Window:", status["window_size"], "Columns:", len(status["columns"]))
    print(logs[0]["request_id"])


if __name__ == "__main__":
    main()
