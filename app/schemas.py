from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, field_validator

from src.data_validation import COORDINATE_LIMITS, TRIP_LIMITS

PassengerCount = Annotated[
    int,
    Field(ge=TRIP_LIMITS["passenger_count"][0], le=TRIP_LIMITS["passenger_count"][1], strict=True),
]
TripDistance = Annotated[
    float,
    Field(ge=TRIP_LIMITS["trip_distance"][0], le=TRIP_LIMITS["trip_distance"][1], strict=True),
]
LONGITUDE_MIN, LONGITUDE_MAX = COORDINATE_LIMITS["pickup_longitude"]
LATITUDE_MIN, LATITUDE_MAX = COORDINATE_LIMITS["pickup_latitude"]
Longitude = Annotated[float, Field(ge=LONGITUDE_MIN, le=LONGITUDE_MAX, strict=True)]
Latitude = Annotated[float, Field(ge=LATITUDE_MIN, le=LATITUDE_MAX, strict=True)]
Code = Annotated[int, Field(ge=1, strict=True)]


class TaxiRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "VendorID": 2,
                "tpep_pickup_datetime": "2015-01-15T19:05:39",
                "passenger_count": 1,
                "trip_distance": 1.59,
                "RateCodeID": 1,
                "pickup_longitude": -73.9939,
                "pickup_latitude": 40.7501,
                "dropoff_longitude": -73.9748,
                "dropoff_latitude": 40.7506,
            }
        },
    )

    VendorID: Code | None = None
    tpep_pickup_datetime: NaiveDatetime
    passenger_count: PassengerCount
    trip_distance: TripDistance
    RateCodeID: Code | None = None
    pickup_longitude: Longitude | None = None
    pickup_latitude: Latitude | None = None
    dropoff_longitude: Longitude | None = None
    dropoff_latitude: Latitude | None = None

    @field_validator("tpep_pickup_datetime", mode="before")
    @classmethod
    def validate_datetime_string(cls, value):
        if not isinstance(value, str) or len(value) < 16 or value[10] not in ("T", " "):
            raise ValueError("Use an ISO local date and time")
        return value


class TaxiPrediction(BaseModel):
    predicted_total_usd: float
    expensive_trip: bool
    expensive_trip_probability: float = Field(ge=0, le=1)
    expensive_trip_threshold_usd: float


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_ready: bool
