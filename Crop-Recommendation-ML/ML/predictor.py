"""Reusable crop recommendation prediction engine for ML inference and backend integration."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.advisory import AdvisoryContext, AdvisoryThresholds, generate_advisory
from ML.preprocessing import (
    DOMAIN_BOUNDS,
    FEATURE_COLUMNS,
    load_preprocessor_bundle,
    preprocess_inference_inputs,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "best_crop_model.joblib"
DEFAULT_PREPROCESSOR_PATH = DEFAULT_MODELS_DIR / "preprocessor.joblib"
DEFAULT_METADATA_PATH = DEFAULT_MODELS_DIR / "model_metadata.json"


class CropPredictionInputError(ValueError):
    """Raised when prediction inputs are missing, non-numeric, or out of valid bounds."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        message = "Invalid crop prediction input: " + "; ".join(errors)
        super().__init__(message)


@dataclass(frozen=True)
class CropRecommendation:
    """Single ranked crop recommendation with model probability."""

    rank: int
    crop: str
    probability: float


@dataclass
class PredictionResult:
    """Structured prediction output suitable for CLI checks and backend API responses."""

    recommended_crop: str
    confidence: float
    top_recommendations: list[CropRecommendation]
    validated_inputs: dict[str, float]
    model_info: dict[str, Any]
    advisory: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_crop": self.recommended_crop,
            "confidence": self.confidence,
            "top_recommendations": [asdict(item) for item in self.top_recommendations],
            "validated_inputs": self.validated_inputs,
            "model_info": self.model_info,
            "advisory": self.advisory,
        }


def validate_prediction_input(raw_input: Mapping[str, Any]) -> dict[str, float]:
    """
    Validate all 7 required features (N, P, K, temperature, humidity, ph, rainfall).

    Note: Because the trained model requires 'ph', 'ph' remains a mandatory input
    until a verified hardware or external pH data source is established.
    """
    if not isinstance(raw_input, Mapping):
        raise CropPredictionInputError(
            [f"Expected a mapping/dict of feature values, got {type(raw_input).__name__}."]
        )

    errors: list[str] = []
    missing_features = [col for col in FEATURE_COLUMNS if col not in raw_input]
    if missing_features:
        errors.append(
            f"Missing required feature(s): {', '.join(missing_features)}."
        )

    validated: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        if col not in raw_input:
            continue

        value = raw_input[col]
        if value is None:
            errors.append(f"Feature '{col}' cannot be None/null.")
            continue
        if isinstance(value, bool):
            errors.append(f"Feature '{col}' cannot be a boolean ({value!r}).")
            continue

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            errors.append(
                f"Feature '{col}' must be numeric, got {value!r} ({type(value).__name__})."
            )
            continue

        if not math.isfinite(numeric):
            errors.append(f"Feature '{col}' must be a finite number, got {value!r}.")
            continue

        low, high = DOMAIN_BOUNDS[col]
        if numeric < low or numeric > high:
            errors.append(
                f"Feature '{col}' value {numeric} is outside valid domain bounds [{low}, {high}]."
            )
            continue

        validated[col] = numeric

    if errors:
        raise CropPredictionInputError(errors)

    return validated


class CropPredictor:
    """Reusable inference engine wrapping the saved model and preprocessing artifacts."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        preprocessor_path: str | Path = DEFAULT_PREPROCESSOR_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Saved model artifact not found: {self.model_path}")

        self.model_pipeline = joblib.load(self.model_path)
        bundle = load_preprocessor_bundle(self.preprocessor_path)

        self.feature_pipeline = bundle["feature_pipeline"]
        self.label_encoder = bundle["label_encoder"]
        self.feature_names = tuple(bundle.get("feature_names", FEATURE_COLUMNS))

        if self.feature_names != FEATURE_COLUMNS:
            raise ValueError(
                f"Preprocessor feature mismatch: expected {FEATURE_COLUMNS}, "
                f"got {self.feature_names}."
            )

        self.classifier = (
            self.model_pipeline.named_steps["classifier"]
            if hasattr(self.model_pipeline, "named_steps")
            and "classifier" in self.model_pipeline.named_steps
            else self.model_pipeline
        )
        if not hasattr(self.classifier, "predict_proba"):
            raise TypeError(
                f"Loaded classifier ({type(self.classifier).__name__}) does not support predict_proba()."
            )

        self.metadata: dict[str, Any] = {}
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def predict(
        self,
        sensor_input: Mapping[str, Any],
        top_k: int = 3,
        advisory_context: AdvisoryContext | Mapping[str, Any] | None = None,
        advisory_thresholds: AdvisoryThresholds | None = None,
    ) -> PredictionResult:
        """
        Validate inputs, apply training preprocessing, predict crop probabilities,
        and return the top-k crop recommendations.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")

        validated = validate_prediction_input(sensor_input)
        preprocessed_df = preprocess_inference_inputs(validated, self.feature_pipeline)

        # feature_pipeline outputs numpy arrays inside the training Pipeline, so pass .to_numpy()
        probabilities = self.classifier.predict_proba(preprocessed_df.to_numpy())[0]
        class_indices = np.asarray(self.classifier.classes_, dtype=int)
        class_labels = self.label_encoder.inverse_transform(class_indices)

        ranked_order = np.argsort(probabilities)[::-1]
        limit = min(top_k, len(ranked_order))

        top_recommendations: list[CropRecommendation] = []
        for rank_idx, class_pos in enumerate(ranked_order[:limit], start=1):
            top_recommendations.append(
                CropRecommendation(
                    rank=rank_idx,
                    crop=str(class_labels[class_pos]),
                    probability=round(float(probabilities[class_pos]), 6),
                )
            )

        best = top_recommendations[0]
        advisory_dict: dict[str, Any] | None = None
        if advisory_context is not None:
            advisory_report = generate_advisory(
                recommended_crop=best.crop,
                context=advisory_context,
                thresholds=advisory_thresholds,
            )
            advisory_dict = advisory_report.to_dict()

        model_info = {
            "model_name": self.metadata.get(
                "best_model_name", type(self.classifier).__name__
            ),
            "feature_columns": list(self.feature_names),
            "ph_required": True,
        }

        return PredictionResult(
            recommended_crop=best.crop,
            confidence=best.probability,
            top_recommendations=top_recommendations,
            validated_inputs=validated,
            model_info=model_info,
            advisory=advisory_dict,
        )


def predict_crop(
    sensor_input: Mapping[str, Any],
    top_k: int = 3,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    preprocessor_path: str | Path = DEFAULT_PREPROCESSOR_PATH,
) -> dict[str, Any]:
    """Convenience wrapper for single-call prediction using saved artifacts."""
    predictor = CropPredictor(
        model_path=model_path,
        preprocessor_path=preprocessor_path,
    )
    return predictor.predict(sensor_input, top_k=top_k).to_dict()


def _run_verification_samples() -> None:
    """Verify prediction and validation behaviour against actual dataset samples."""
    from ML.advisory import load_latest_geospatial_context
    from ML.preprocessing import DEFAULT_DATASET_PATH, load_dataset, split_dataset

    predictor = CropPredictor()
    df = load_dataset(DEFAULT_DATASET_PATH)
    _, X_test_raw, _, y_test_labels = split_dataset(
        df, test_size=0.2, random_state=42, stratify=True
    )

    print("=== Crop Predictor Verification (Actual Untouched Test Samples) ===")
    print(f"Loaded Model: {predictor.metadata.get('best_model_name', 'Unknown')}")

    # Select 3 distinct crops from the untouched test split for sample verification
    chosen_crops = ["rice", "jute", "chickpea"]
    for crop_name in chosen_crops:
        mask = y_test_labels == crop_name
        sample_row = X_test_raw.loc[mask].iloc[0].to_dict()
        result = predictor.predict(sample_row, top_k=3)
        print(f"\nActual Crop: {crop_name} | Input: {sample_row}")
        print(
            f"  Predicted: {result.recommended_crop} (confidence={result.confidence:.4f})"
        )
        print("  Top 3    :", [(r.crop, r.probability) for r in result.top_recommendations])

    # Verify separate advisory scaffold integration (read-only geospatial context)
    geo_ctx = load_latest_geospatial_context()
    advisory_sample = X_test_raw.loc[y_test_labels == "rice"].iloc[0].to_dict()
    ctx = AdvisoryContext(
        soil_moisture=42.5,
        tds=310.0,
        rainfall_mm=geo_ctx["latest_daily"]["rainfall_mm"] if geo_ctx and "latest_daily" in geo_ctx else None,
        sar_water_sq_km=(
            geo_ctx["latest_monthly_water"]["sar_water_sq_km"]
            if geo_ctx and "latest_monthly_water" in geo_ctx
            else None
        ),
        era5_runoff_proxy_mm=(
            geo_ctx["latest_daily"]["era5_runoff_proxy_mm"]
            if geo_ctx and "latest_daily" in geo_ctx
            else None
        ),
        context_date=(
            geo_ctx["latest_daily"]["date"]
            if geo_ctx and "latest_daily" in geo_ctx
            else None
        ),
        ph_source="manual_test_input",
    )
    with_advisory = predictor.predict(advisory_sample, top_k=3, advisory_context=ctx)
    print("\n=== Advisory Scaffold Check ===")
    print("  Advisory status :", with_advisory.advisory["status"])
    print("  Observed context:", with_advisory.advisory["observed_context"])
    print("  Notes           :", with_advisory.advisory["notes"])

    # Verify invalid, missing, and out-of-range error handling
    print("\n=== Input Validation Error Checks ===")
    invalid_cases = [
        ("Missing pH", {"N": 90, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "rainfall": 200.0}),
        ("Out-of-range pH", {"N": 90, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 16.5, "rainfall": 200.0}),
        ("Negative N & NaN", {"N": -5, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": float("nan")}),
        ("Non-numeric string", {"N": "abc", "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0}),
    ]
    for case_name, payload in invalid_cases:
        try:
            predictor.predict(payload)
            raise AssertionError(f"Expected CropPredictionInputError for {case_name}")
        except CropPredictionInputError as exc:
            print(f"  [{case_name}] Caught cleanly -> {exc}")


if __name__ == "__main__":
    _run_verification_samples()
