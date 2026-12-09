import pandas as pd

from src.data_validation import (
    CLASS_TARGET,
    COORDINATE_LIMITS,
    FEATURES,
    LABEL_LIMITS,
    NUMERIC_INPUTS,
    PICKUP_DATETIME,
    PRICE_THRESHOLD,
    TARGET,
    TRIP_LIMITS,
    validate_raw_schema,
)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    pickup = pd.to_datetime(data[PICKUP_DATETIME], errors="coerce")
    features = data.loc[:, list(NUMERIC_INPUTS)].apply(pd.to_numeric, errors="coerce")
    features["pickup_hour"] = pickup.dt.hour
    features["pickup_weekday"] = pickup.dt.dayofweek
    for column, bounds in COORDINATE_LIMITS.items():
        features[column] = features[column].where(features[column].between(*bounds))
    return features.loc[:, list(FEATURES)]


def prepare_taxi_data(raw: pd.DataFrame) -> pd.DataFrame:
    validate_raw_schema(raw)
    data = raw.copy()
    features = prepare_features(raw)
    data[list(FEATURES)] = features
    data[PICKUP_DATETIME] = pd.to_datetime(raw[PICKUP_DATETIME], errors="coerce")
    data[TARGET] = pd.to_numeric(raw[TARGET], errors="coerce")
    valid = data[PICKUP_DATETIME].notna()
    for column, bounds in (TRIP_LIMITS | LABEL_LIMITS).items():
        valid &= data[column].between(*bounds)
    prepared = data.loc[valid].copy()
    prepared[CLASS_TARGET] = (prepared[TARGET] >= PRICE_THRESHOLD).astype(int)
    return prepared
