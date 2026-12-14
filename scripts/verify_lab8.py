import json
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from app.trip_data import LABELLED_FILE, REFERENCE_SIZE, load_trips
from scripts.lab8_report import write_summary
from scripts.send_taxi import send

API = "http://127.0.0.1:8000"
ALERTMANAGER = "http://127.0.0.1:9093"
OUTPUT = Path("lab8-results")


def fetch(server, path):
    with urlopen(server + path, timeout=10) as response:
        return response.read()


def data(path):
    return json.loads(fetch(API, path))


def save(name, value):
    (OUTPUT / (name + ".json")).write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(name, json.dumps(value), flush=True)


def wait(check, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if value := check():
                return value
        except (URLError, TimeoutError):
            pass
        time.sleep(2)
    raise AssertionError(f"Timeout: {check.__name__}")


def active_alert(name):
    alerts = json.loads(fetch(ALERTMANAGER, "/api/v2/alerts"))
    return next((row for row in alerts if row["labels"].get("alertname") == name
                 and row["status"]["state"] == "active"), None)


def drift(detected):
    report = data("/monitoring/status")
    return report if report.get("window_size") == 300 and (
        report.get("drift_detected") is detected
    ) else None


def quality(scenario):
    report = data("/monitoring/quality")
    return report if report["status"] == "ready" and report["scenario"] == scenario else None


def accepted():
    report = data("/monitoring/training")
    return next((item for item in report["events"] if item["status"] == "accepted"), None)


def main():
    OUTPUT.mkdir(exist_ok=True)
    trips = load_trips(LABELLED_FILE, skip=REFERENCE_SIZE, labelled=True)

    def flow(name, count=300, mode="normal", rate=40, feedback=False):
        result = send(API, trips, count, rate, 42, mode, 1, feedback, workers=4)
        assert result["http_statuses"] == {"422" if mode == "invalid" else "200": count}, result
        save(name, result)
        return result

    initial = data("/monitoring/training")["active_version"]
    flow("normal-traffic", feedback=True)
    save("normal-drift", wait(lambda: drift(False)))
    save("normal-quality", wait(lambda: quality("normal")))
    (OUTPUT / "normal.html").write_bytes(fetch(API, "/monitoring/report"))

    flow("shifted-traffic", mode="data-drift")
    save("data-drift", wait(lambda: drift(True)))
    save("data-drift-alert", wait(lambda: active_alert("TaxiDataDrift")))
    (OUTPUT / "data-drift.html").write_bytes(fetch(API, "/monitoring/report"))
    wait(lambda: any(e["alert"] == "TaxiDataDrift" and e["status"] == "waiting"
                     for e in data("/monitoring/training")["events"]))
    flow("restore-distribution")
    wait(lambda: drift(False))
    wait(lambda: not active_alert("TaxiDataDrift"))

    result = flow("concept-traffic", mode="concept-drift", feedback=True)
    assert result["labelled"] == 300

    def concept_or_accepted():
        report = quality("concept-drift")
        return report if report and report["degraded"] else accepted()

    save("observed-concept-shift", wait(concept_or_accepted))
    alerts = json.loads(fetch(ALERTMANAGER, "/api/v2/alerts"))
    save("concept-alerts", alerts)
    event = wait(accepted)
    details = event["detail"]
    assert details["scenario"] == "concept-drift" and details["active"]["rmse"] > (
        details["candidate"]["rmse"]
    )
    save("training", event)
    upgraded = details["new_version"]
    assert initial != upgraded
    wait(lambda: data("/monitoring/training")["active_version"] == upgraded)
    flow("after-training", mode="concept-drift", feedback=True)
    save("quality-after-training", wait(lambda: quality("concept-drift")))

    flow("invalid-traffic", count=140, mode="invalid")
    save("invalid-alert", wait(lambda: active_alert("TaxiInvalidRequests")))
    for rate in (20, 50, 100):
        flow(f"load-{rate}", count=80, rate=rate)

    latest = data("/inference-logs?limit=1")["records"][0]["request_id"]
    subprocess.run(["docker", "compose", "restart", "api", "trainer"], check=True)
    wait(lambda: data("/health")["model_ready"])
    assert data("/monitoring/training")["active_version"] == upgraded
    assert data("/inference-logs?limit=1")["records"][0]["request_id"] == latest
    with (OUTPUT / "docker-compose.txt").open("w", encoding="utf-8") as file:
        subprocess.run(["docker", "compose", "ps"], stdout=file, check=True)
    write_summary(OUTPUT)


if __name__ == "__main__":
    main()
