import great_expectations as gx
import pandas as pd

from src.data_validation import PICKUP_DATETIME, TARGET

DROPOFF_DATETIME = "tpep_dropoff_datetime"
REQUIRED_VALUES = ("VendorID", PICKUP_DATETIME, DROPOFF_DATETIME)
RANGES = {
    "trip_distance": (0, 50),
    "fare_amount": (0, 200),
    TARGET: (0, 250),
    "passenger_count": (1, 8),
}
CATEGORIES = {
    "VendorID": (1, 2),
    "RateCodeID": (1, 2, 3, 4, 5, 6),
    "payment_type": (1, 2, 3, 4, 5, 6),
    "store_and_fwd_flag": ("Y", "N"),
}


def build_lab2_suite() -> gx.ExpectationSuite:
    suite = gx.ExpectationSuite(name="nyc_taxi_contract")
    for column in REQUIRED_VALUES:
        suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=column))
    for column, (minimum, maximum) in RANGES.items():
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeBetween(
                column=column, min_value=minimum, max_value=maximum
            )
        )
    for column, values in CATEGORIES.items():
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToBeInSet(column=column, value_set=list(values))
        )
    return suite


def parse_lab2_dates(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(
        **{
            column: pd.to_datetime(data[column], errors="coerce")
            for column in (PICKUP_DATETIME, DROPOFF_DATETIME)
        }
    )


def clean_lab2_data(raw: pd.DataFrame) -> pd.DataFrame:
    data = parse_lab2_dates(raw.drop_duplicates())
    valid = data["trip_distance"].gt(0) & data[list(REQUIRED_VALUES)].notna().all(axis=1)
    for column, bounds in RANGES.items():
        valid &= data[column].between(*bounds)
    for column, values in CATEGORIES.items():
        valid &= data[column].isin(values)
    return data.loc[valid].copy()
