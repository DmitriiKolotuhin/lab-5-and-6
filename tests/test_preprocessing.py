import pandas as pd
import pytest

from src.data_validation import FEATURES
from src.preprocessing import prepare_features, prepare_taxi_data


def valid_rows(sample, count=2):
    return prepare_taxi_data(sample).iloc[:count].loc[:, sample.columns].reset_index(drop=True)


def test_input_remains_unchanged(taxi_sample):
    original = taxi_sample.copy(deep=True)
    prepare_taxi_data(taxi_sample)
    pd.testing.assert_frame_equal(taxi_sample, original)


@pytest.mark.parametrize(
    ("column", "invalid"),
    [
        ("total_amount", -1),
        ("total_amount", None),
        ("trip_distance", 0),
        ("passenger_count", 9),
        ("tpep_pickup_datetime", None),
    ],
)
def test_invalid_training_records_removed(taxi_sample, column, invalid):
    raw = valid_rows(taxi_sample)
    raw[column] = raw[column].astype(object)
    raw.loc[0, column] = invalid
    assert prepare_taxi_data(raw).index.tolist() == [1]


@pytest.mark.parametrize(
    ("amount", "label"),
    [("0.01", 0), ("29.99", 0), ("30", 1), ("300", 1)],
)
def test_numeric_conversion_and_class_boundary(taxi_sample, amount, label):
    prepared = prepare_taxi_data(valid_rows(taxi_sample, 1).assign(total_amount=amount))
    assert prepared["total_amount"].iloc[0] == float(amount)
    assert prepared["expensive_trip"].iloc[0] == label


def test_features_use_same_order_for_training_and_prediction(taxi_sample):
    raw = valid_rows(taxi_sample, 1).assign(
        tpep_pickup_datetime="2015-01-05 21:00:00",
        VendorID=None,
        pickup_longitude=0,
        pickup_latitude=42,
    )
    features = prepare_features(raw.drop(columns="total_amount"))
    assert tuple(features) == FEATURES
    assert features.iloc[0]["pickup_hour"] == 21
    assert features.iloc[0]["pickup_weekday"] == 0
    assert pd.isna(features.iloc[0]["VendorID"])
    assert pd.isna(features.iloc[0]["pickup_longitude"])
    assert features.iloc[0]["pickup_latitude"] == 42
    pd.testing.assert_frame_equal(features, prepare_taxi_data(raw)[list(FEATURES)])
