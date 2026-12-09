import great_expectations as gx
import pandas as pd
import pytest

from src.lab2_contract import build_lab2_suite, clean_lab2_data, parse_lab2_dates


@pytest.fixture(scope="module")
def validate_contract():
    context = gx.get_context(mode="ephemeral")
    source = context.data_sources.add_pandas("pandas_taxi")
    asset = source.add_dataframe_asset(name="taxi_data")
    definition = asset.add_batch_definition_whole_dataframe("taxi_batch")
    suite = context.suites.add(build_lab2_suite())

    def validate(data):
        batch = definition.get_batch(batch_parameters={"dataframe": parse_lab2_dates(data)})
        return batch.validate(suite)

    return validate


@pytest.fixture
def valid_trip(taxi_sample):
    return clean_lab2_data(taxi_sample).iloc[[0]].reset_index(drop=True)


def test_all_lab2_expectations_pass_for_cleaned_real_sample(taxi_sample, validate_contract):
    cleaned = clean_lab2_data(taxi_sample)
    assert 0 < len(cleaned) < len(taxi_sample)
    assert cleaned["trip_distance"].gt(0).all()
    assert not cleaned.duplicated().any()
    result = validate_contract(cleaned)
    assert result.statistics["evaluated_expectations"] == 11
    assert result.success, result


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("VendorID", None),
        ("tpep_pickup_datetime", None),
        ("tpep_dropoff_datetime", "bad date"),
        ("trip_distance", -1),
        ("trip_distance", 50.01),
        ("fare_amount", -0.01),
        ("fare_amount", 200.01),
        ("total_amount", -0.01),
        ("total_amount", 250.01),
        ("passenger_count", 0),
        ("passenger_count", 9),
        ("VendorID", 3),
        ("RateCodeID", 7),
        ("payment_type", 7),
        ("store_and_fwd_flag", "X"),
    ],
)
def test_contract_detects_anomalies(valid_trip, validate_contract, column, value):
    invalid_trip = valid_trip.assign(**{column: value})
    records = pd.concat([valid_trip, invalid_trip], ignore_index=True)
    assert not validate_contract(records).success
    assert clean_lab2_data(records).index.tolist() == [0]


def test_contract_ranges_include_boundary_values(valid_trip, validate_contract):
    upper = valid_trip.assign(
        trip_distance=50, fare_amount=200, total_amount=250, passenger_count=8
    )
    lower = valid_trip.assign(trip_distance=0, fare_amount=0, total_amount=0, passenger_count=1)
    records = pd.concat([upper, lower], ignore_index=True)
    assert validate_contract(records).success
    assert clean_lab2_data(records).index.tolist() == [0]


def test_cleaning_only_removes_full_row_duplicates(valid_trip):
    different_trip = valid_trip.assign(tpep_dropoff_datetime=pd.Timestamp("2015-01-16 00:00:00"))
    records = pd.concat([valid_trip, valid_trip, different_trip], ignore_index=True)
    assert clean_lab2_data(records).index.tolist() == [0, 2]
