from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app.schemas import TaxiPrediction, TaxiRequest
from src.data_validation import FEATURES, PRICE_THRESHOLD
from src.preprocessing import prepare_features


@dataclass(frozen=True)
class TaxiModels:
    classifier: Pipeline
    regressor: Pipeline

    @classmethod
    def load(cls, directory: Path):
        classifier = joblib.load(directory / "model_classification.joblib")
        regressor = joblib.load(directory / "model_regression.joblib")
        for model in (classifier, regressor):
            check_is_fitted(model)
            if tuple(model.feature_names_in_) != FEATURES:
                raise ValueError("Model features do not match preprocessing")
        if tuple(classifier.classes_) != (0, 1):
            raise ValueError("Classifier labels do not match service contract")
        return cls(classifier, regressor)

    def predict(self, request: TaxiRequest) -> TaxiPrediction:
        features = prepare_features(pd.DataFrame([request.model_dump()]))
        return TaxiPrediction(
            predicted_total_usd=float(self.regressor.predict(features)[0]),
            expensive_trip=bool(self.classifier.predict(features)[0]),
            expensive_trip_probability=float(self.classifier.predict_proba(features)[0, 1]),
            expensive_trip_threshold_usd=PRICE_THRESHOLD,
        )
