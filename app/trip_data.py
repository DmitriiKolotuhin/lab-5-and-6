from itertools import islice
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from app.schemas import TaxiRequest
from src.data_validation import COORDINATE_LIMITS, NUMERIC_INPUTS, PICKUP_DATETIME, TARGET

REFERENCE_SIZE = 800
TRIP_COLUMNS = [PICKUP_DATETIME, *NUMERIC_INPUTS]
REFERENCE_FILE = Path(__file__).resolve().parents[1] / "data" / "monitoring_trips.csv.gz"


LABELLED_FILE = REFERENCE_FILE.with_name("labelled_trips.csv.gz")


def load_trips(path: Path, *, skip=0, limit=1200, labelled=False):
    columns = [*TRIP_COLUMNS, TARGET] if labelled else TRIP_COLUMNS
    chunks = pd.read_csv(path, usecols=columns, chunksize=5000)
    rows = (row for chunk in chunks for row in chunk.loc[:, columns].itertuples(
        index=False, name=None
    ))
    trips = []
    for pickup, *values in islice(rows, skip, skip + limit):
        fare = values.pop() if labelled else None
        if labelled and not 0 < fare <= 300:
            continue
        payload = {PICKUP_DATETIME: pickup}
        for column, value in zip(NUMERIC_INPUTS, values, strict=True):
            bounds = COORDINATE_LIMITS.get(column)
            if pd.isna(value) or (bounds and not bounds[0] <= value <= bounds[1]):
                value = None
            if column in {"VendorID", "RateCodeID", "passenger_count"} and value is not None:
                value = int(value) if int(value) == value else value
            payload[column] = value
        try:
            trip = TaxiRequest.model_validate(payload).model_dump(mode="json")
            trips.append((trip, float(fare)) if labelled else trip)
        except (ValidationError, OverflowError):
            continue
    return trips
