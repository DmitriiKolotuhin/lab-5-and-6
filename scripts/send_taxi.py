import argparse
import json
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.trip_data import LABELLED_FILE, REFERENCE_SIZE, load_trips


def post(url, path, payload):
    request = Request(
        url.rstrip("/") + path, json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            return response.status, response.headers.get("X-Request-ID")
    except HTTPError as exc:
        with exc:
            return exc.code, exc.headers.get("X-Request-ID")
    except URLError:
        return 0, None


def select_trips(trips, count, mode, strength, rng):
    if mode == "data-drift":
        distances = sorted(trip["trip_distance"] for trip, _ in trips)
        cutoff = distances[int(0.75 * (len(distances) - 1))]
        shifted = [
            item for item in trips
            if (item[0]["trip_distance"] >= cutoff and item[0]["passenger_count"] >= 2
                and int(item[0]["tpep_pickup_datetime"][11:13]) >= 18)
        ]
        if not shifted:
            raise ValueError("Selected source has no trips for the drift experiment")
        return [rng.choice(shifted if rng.random() < min(strength, 1) else trips)
                for _ in range(count)]
    return rng.sample(trips, count) if count <= len(trips) else rng.choices(trips, k=count)


def send(url, trips, count, rate, seed, mode="normal", strength=1, feedback=False, workers=4):
    selected = select_trips(trips, count, mode, strength, random.Random(seed))

    def request(item):
        trip, fare = item
        if mode == "invalid":
            trip = {**trip, "trip_distance": "invalid"}
        started = time.monotonic()
        status, request_id = post(url, "/predict", trip)
        duration = time.monotonic() - started
        feedback_status = None
        if feedback and status == 200:
            if mode == "concept-drift":
                fare = min(300, round(fare * (1 + strength), 2))
            feedback_status, _ = post(url, "/feedback", {
                "request_id": request_id, "actual_total_usd": fare, "scenario": mode,
            })
        return status, duration, feedback_status

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for index, item in enumerate(selected):
            if rate:
                time.sleep(max(0, started + index / rate - time.monotonic()))
            pending.append(pool.submit(request, item))
        results = [task.result() for task in pending]
    elapsed = time.monotonic() - started
    durations = sorted(duration * 1000 for _, duration, _ in results)
    statuses = {}
    for status, _, _ in results:
        statuses[str(status)] = statuses.get(str(status), 0) + 1
    return {
        "mode": mode, "requests": count, "http_statuses": statuses,
        "success": statuses.get("200", 0), "errors": count - statuses.get("200", 0),
        "labelled": sum(code == 201 for _, _, code in results), "elapsed_seconds": elapsed,
        "throughput_per_second": count / elapsed, "mean_ms": statistics.mean(durations),
        "median_ms": statistics.median(durations),
        "p95_ms": durations[math.ceil(0.95 * count) - 1],
        "p99_ms": durations[math.ceil(0.99 * count) - 1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--skip", type=int)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--rate", type=float, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["normal", "data-drift", "concept-drift", "invalid"],
                        default="normal")
    parser.add_argument("--strength", type=float, default=1)
    parser.add_argument("--feedback", action="store_true")
    args = parser.parse_args()
    skip = args.skip if args.skip is not None else (200_000 if args.data else REFERENCE_SIZE)
    if not (args.count > 0 and args.workers > 0 and 0 <= args.rate < math.inf and skip >= 0
            and 0 < args.strength < math.inf):
        parser.error("Invalid experiment settings")
    trips = load_trips(args.data or LABELLED_FILE, skip=skip, labelled=True)
    if not trips:
        parser.error("No valid trips in the selected rows")
    result = send(
        args.url, trips, args.count, args.rate, args.seed, args.mode, args.strength,
        args.feedback or args.mode == "concept-drift", args.workers,
    )
    print(json.dumps(result, indent=2))
    expected = "422" if args.mode == "invalid" else "200"
    if result["http_statuses"] != {expected: args.count}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
