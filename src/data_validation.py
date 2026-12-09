import pandas as pd

PICKUP_DATETIME = "tpep_pickup_datetime"
TARGET = "total_amount"
CLASS_TARGET = "expensive_trip"
PRICE_THRESHOLD = 30.0
LONGITUDES = ("pickup_longitude", "dropoff_longitude")
LATITUDES = ("pickup_latitude", "dropoff_latitude")
NUMERIC_INPUTS = (
    "VendorID",
    "passenger_count",
    "trip_distance",
    "RateCodeID",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
)
RAW_COLUMNS = ("VendorID", PICKUP_DATETIME, *NUMERIC_INPUTS[1:], TARGET)
FEATURES = (*NUMERIC_INPUTS, "pickup_hour", "pickup_weekday")
TRIP_LIMITS = {"passenger_count": (1, 8), "trip_distance": (0.01, 100)}
LABEL_LIMITS = {TARGET: (0.01, 300)}
COORDINATE_LIMITS = dict.fromkeys(LONGITUDES, (-75, -72)) | dict.fromkeys(LATITUDES, (39, 42))


def validate_raw_schema(data: pd.DataFrame, min_rows: int = 1) -> None:
    if data.columns.has_duplicates:
        raise ValueError("Duplicate column names")
    missing = set(RAW_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(data) < min_rows:
        raise ValueError("Not enough rows")
    if not pd.to_datetime(data[PICKUP_DATETIME], errors="coerce").notna().any():
        raise ValueError("No valid pickup timestamps")
    if not pd.to_numeric(data[TARGET], errors="coerce").notna().any():
        raise ValueError("No numeric target values")


def validate_prepared_data(data: pd.DataFrame) -> None:
    if data.empty:
        raise ValueError("No rows after cleaning")
    if data[PICKUP_DATETIME].isna().any():
        raise ValueError("Missing pickup timestamps")
    limits = TRIP_LIMITS | LABEL_LIMITS | {"pickup_hour": (0, 23), "pickup_weekday": (0, 6)}
    for column, bounds in limits.items():
        values = data[column]
        if not pd.api.types.is_numeric_dtype(values) or not values.between(*bounds).all():
            raise ValueError(f"Invalid {column}")
    for column, bounds in COORDINATE_LIMITS.items():
        if not data[column].dropna().between(*bounds).all():
            raise ValueError(f"Invalid {column}")
    expected = (data[TARGET] >= PRICE_THRESHOLD).astype(int)
    if not data[CLASS_TARGET].equals(expected):
        raise ValueError("Inconsistent expensive_trip labels")
