import argparse
import json
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

from app.trip_data import REFERENCE_FILE, REFERENCE_SIZE, load_trips


def send(url, trips, count, rate, seed):
    generator = random.Random(seed)
    selected = generator.sample(trips, count) if count <= len(trips) else (
        generator.choices(trips, k=count)
    )
    started = time.monotonic()
    for index, trip in enumerate(selected):
        if rate:
            time.sleep(max(0, started + index / rate - time.monotonic()))
        request = Request(
            url.rstrip("/") + "/predict", json.dumps(trip).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=15) as response:
            if response.status != 200:
                raise RuntimeError(f"Unexpected response: {response.status}")
            json.load(response)
    return len(selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--skip", type=int)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--rate", type=float, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    skip = args.skip if args.skip is not None else (200_000 if args.data else REFERENCE_SIZE)
    if args.count < 1 or not 0 <= args.rate < float("inf") or skip < 0:
        parser.error("Use a positive count and finite nonnegative rate and skip")
    trips = load_trips(args.data or REFERENCE_FILE, skip=skip)
    if not trips:
        parser.error("No valid trips in the selected rows")
    print(f"Sent {send(args.url, trips, args.count, args.rate, args.seed)} requests")


if __name__ == "__main__":
    main()
