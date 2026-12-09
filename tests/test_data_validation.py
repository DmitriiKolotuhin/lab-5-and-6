import pandas as pd
import pytest

from src.data_validation import RAW_COLUMNS, validate_prepared_data, validate_raw_schema
from src.preprocessing import prepare_taxi_data


def test_real_sample_has_source_columns(taxi_sample):
    assert len(taxi_sample) == 600
    assert set(RAW_COLUMNS).issubset(taxi_sample.columns)
    validate_raw_schema(taxi_sample, min_rows=20)


def test_real_sample_is_valid_after_cleaning(taxi_sample):
    prepared = prepare_taxi_data(taxi_sample)
    validate_prepared_data(prepared)
    assert prepared["expensive_trip"].nunique() == 2


def test_missing_column(taxi_sample):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_raw_schema(taxi_sample.drop(columns="total_amount"))


def test_duplicate_column(taxi_sample):
    duplicate = pd.concat([taxi_sample, taxi_sample[["VendorID"]]], axis=1)
    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_raw_schema(duplicate)


def test_empty_sample(taxi_sample):
    with pytest.raises(ValueError, match="Not enough rows"):
        validate_raw_schema(taxi_sample.iloc[:0])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("tpep_pickup_datetime", None, "No valid pickup timestamps"),
        ("total_amount", None, "No numeric target values"),
    ],
)
def test_entirely_invalid_required_values(taxi_sample, column, value, message):
    with pytest.raises(ValueError, match=message):
        validate_raw_schema(taxi_sample.assign(**{column: value}))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("trip_distance", -1, "Invalid trip_distance"),
        ("pickup_weekday", 7, "Invalid pickup_weekday"),
        ("pickup_longitude", 0, "Invalid pickup_longitude"),
        ("expensive_trip", -1, "Inconsistent expensive_trip labels"),
    ],
)
def test_invalid_prepared_data(taxi_sample, column, value, message):
    prepared = prepare_taxi_data(taxi_sample)
    prepared.loc[prepared.index[0], column] = value
    with pytest.raises(ValueError, match=message):
        validate_prepared_data(prepared)
