import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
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
        except OSError:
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


def screenshot(name, url):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        return
    with tempfile.TemporaryDirectory() as profile:
        try:
            subprocess.run(
                [chrome, "--headless", "--no-sandbox", "--disable-dev-shm-usage",
                 "--window-size=1280,920", "--virtual-time-budget=7000",
                 f"--user-data-dir={profile}",
                 f"--screenshot={(OUTPUT / (name + '.png')).resolve()}", url],
                check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"Screenshot unavailable: {name}: {exc}", flush=True)


def main():
    OUTPUT.mkdir(exist_ok=True)
    trips = load_trips(LABELLED_FILE, skip=REFERENCE_SIZE, labelled=True)

    def flow(name, count=300, mode="normal", rate=40, feedback=False):
        started_at = time.time()
        result = send(API, trips, count, rate, 42, mode, 1, feedback, workers=4)
        result["started_at"] = started_at
        assert result["http_statuses"] == {"422" if mode == "invalid" else "200": count}, result
        save(name, result)
        return result

    initial = data("/monitoring/training")["active_version"]
    flow("normal-traffic", feedback=True)
    save("normal-drift", wait(lambda: drift(False)))
    normal = wait(lambda: quality("normal"))
    assert not normal["degraded"], normal
    save("normal-quality", normal)
    screenshot("grafana-normal", "http://127.0.0.1:3000/d/taxi-monitoring")
    (OUTPUT / "normal.html").write_bytes(fetch(API, "/monitoring/report"))

    flow("shifted-traffic", mode="data-drift")
    save("data-drift", wait(lambda: drift(True)))
    data_alert = wait(lambda: active_alert("TaxiDataDrift"))
    save("data-drift-alert", data_alert | {"seen_at": time.time()})
    screenshot("grafana-data-drift", "http://127.0.0.1:3000/d/taxi-monitoring")
    screenshot("evidently", API + "/monitoring/report")
    screenshot("alertmanager", ALERTMANAGER + "/#/alerts")
    screenshot("prometheus-alerts", "http://127.0.0.1:9090/alerts")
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
    screenshot("training", API + "/monitoring/training")
    upgraded = details["new_version"]
    assert initial != upgraded
    wait(lambda: data("/monitoring/training")["active_version"] == upgraded)
    flow("after-training", mode="concept-drift", feedback=True)
    save("quality-after-training", wait(lambda: quality("concept-drift")))

    flow("invalid-traffic", count=140, mode="invalid")
    invalid = wait(lambda: active_alert("TaxiInvalidRequests"))
    save("invalid-alert", invalid | {"seen_at": time.time()})
    container = subprocess.check_output(["docker", "compose", "ps", "-q", "api"], text=True).strip()
    for rate in (20, 50, 100):
        with subprocess.Popen(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", container],
            stdout=subprocess.PIPE, text=True,
        ) as process:
            flow(f"load-{rate}", count=80, rate=rate)
            snapshot, _ = process.communicate(timeout=10)
        if process.returncode == 0 and snapshot.strip():
            save(f"resources-{rate}", json.loads(snapshot))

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
