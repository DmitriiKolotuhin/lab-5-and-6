from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def taxi_sample():
    return pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "taxi_sample.csv")
