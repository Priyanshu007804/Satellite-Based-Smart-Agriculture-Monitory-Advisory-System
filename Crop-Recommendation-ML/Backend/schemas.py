"""Pydantic request and response schemas for the Crop Recommendation Backend API."""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

CROP_ML_ROOT = Path(__file__).resolve().parent.parent
if str(CROP_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(CROP_ML_ROOT))

from ML.preprocessing import DOMAIN_BOUNDS


def _validate_strict_finite_float(value: Any) -> float:
    """Reject booleans and non-finite numbers before Pydantic float coercion."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid numeric sensor measurements.")
    if value is None:
        raise ValueError("Value cannot be null.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a numeric value, got {value!r}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Numeric value must be finite, got {value!r}.")
    return numeric


def _validate_optional_finite_float(value: Any) -> float | None:
    """Validate optional numeric measurements without inventing missing values."""
    if value is None:
        return None
    return _validate_strict_finite_float(value)


def _validate_strict_int(value: Any) -> int:
    """Reject booleans and non-integer values for integer parameters like top_k."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid integers.")
    if not isinstance(value, int):
        raise ValueError(f"Expected an integer value, got {value!r}.")
    return value


StrictFiniteFloat = Annotated[float, BeforeValidator(_validate_strict_finite_float)]
OptionalFiniteFloat = Annotated[
    float | None, BeforeValidator(_validate_optional_finite_float)
]
StrictInt = Annotated[int, BeforeValidator(_validate_strict_int)]


class SensorIngestRequest(BaseModel):
    """
    Incoming ESP32 IoT sensor telemetry payload.

    Notes on hardware alignment:
    - ESP32 nodes typically carry DHT22 (temperature, humidity), soil moisture,
      NPK, and TDS sensors; 'ph' is optional here because a hardware pH sensor
      is not assumed.
    - Missing measurements remain None (SQL NULL) and are never fabricated.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    device_id: str = Field(..., min_length=1, max_length=128)
    recorded_at: datetime | None = None

    N: OptionalFiniteFloat = Field(
        default=None,
        validation_alias=AliasChoices("N", "nitrogen"),
        ge=DOMAIN_BOUNDS["N"][0],
        le=DOMAIN_BOUNDS["N"][1],
    )
    P: OptionalFiniteFloat = Field(
        default=None,
        validation_alias=AliasChoices("P", "phosphorus"),
        ge=DOMAIN_BOUNDS["P"][0],
        le=DOMAIN_BOUNDS["P"][1],
    )
    K: OptionalFiniteFloat = Field(
        default=None,
        validation_alias=AliasChoices("K", "potassium"),
        ge=DOMAIN_BOUNDS["K"][0],
        le=DOMAIN_BOUNDS["K"][1],
    )
    temperature: OptionalFiniteFloat = Field(
        default=None,
        ge=DOMAIN_BOUNDS["temperature"][0],
        le=DOMAIN_BOUNDS["temperature"][1],
    )
    humidity: OptionalFiniteFloat = Field(
        default=None,
        ge=DOMAIN_BOUNDS["humidity"][0],
        le=DOMAIN_BOUNDS["humidity"][1],
    )
    soil_moisture: OptionalFiniteFloat = Field(default=None, ge=0.0)
    tds: OptionalFiniteFloat = Field(default=None, ge=0.0)
    ph: OptionalFiniteFloat = Field(
        default=None,
        ge=DOMAIN_BOUNDS["ph"][0],
        le=DOMAIN_BOUNDS["ph"][1],
    )
    rainfall: OptionalFiniteFloat = Field(
        default=None,
        ge=DOMAIN_BOUNDS["rainfall"][0],
        le=DOMAIN_BOUNDS["rainfall"][1],
    )

    @model_validator(mode="after")
    def ensure_device_and_at_least_one_reading(self) -> SensorIngestRequest:
        self.device_id = self.device_id.strip()
        if not self.device_id:
            raise ValueError("device_id cannot be blank.")

        measurement_fields = (
            self.N,
            self.P,
            self.K,
            self.temperature,
            self.humidity,
            self.soil_moisture,
            self.tds,
            self.ph,
            self.rainfall,
        )
        if all(val is None for val in measurement_fields):
            raise ValueError(
                "At least one sensor measurement must be provided in the payload."
            )
        return self


class SensorReadingResponse(BaseModel):
    """Stored ESP32 sensor reading returned by ingest and retrieval endpoints."""

    id: int
    device_id: str
    recorded_at: str | None = None
    received_at: str
    N: float | None = None
    P: float | None = None
    K: float | None = None
    temperature: float | None = None
    humidity: float | None = None
    soil_moisture: float | None = None
    tds: float | None = None
    ph: float | None = None
    rainfall: float | None = None
    hardware_notes: list[str] = Field(default_factory=list)


class AdvisoryContextInput(BaseModel):
    """Optional contextual telemetry for the separate advisory component."""

    model_config = ConfigDict(extra="forbid")

    soil_moisture: OptionalFiniteFloat = Field(default=None, ge=0.0)
    tds: OptionalFiniteFloat = Field(default=None, ge=0.0)
    rainfall_mm: OptionalFiniteFloat = Field(default=None, ge=0.0)
    ph_source: str | None = Field(default=None, max_length=128)
    include_geospatial_context: bool = False


class PredictRequest(BaseModel):
    """
    Crop prediction request requiring all 7 ML features.

    'ph' remains mandatory until a verified hardware or external pH source is established.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    N: StrictFiniteFloat = Field(
        ...,
        validation_alias=AliasChoices("N", "nitrogen"),
        ge=DOMAIN_BOUNDS["N"][0],
        le=DOMAIN_BOUNDS["N"][1],
    )
    P: StrictFiniteFloat = Field(
        ...,
        validation_alias=AliasChoices("P", "phosphorus"),
        ge=DOMAIN_BOUNDS["P"][0],
        le=DOMAIN_BOUNDS["P"][1],
    )
    K: StrictFiniteFloat = Field(
        ...,
        validation_alias=AliasChoices("K", "potassium"),
        ge=DOMAIN_BOUNDS["K"][0],
        le=DOMAIN_BOUNDS["K"][1],
    )
    temperature: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["temperature"][0],
        le=DOMAIN_BOUNDS["temperature"][1],
    )
    humidity: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["humidity"][0],
        le=DOMAIN_BOUNDS["humidity"][1],
    )
    ph: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["ph"][0],
        le=DOMAIN_BOUNDS["ph"][1],
    )
    rainfall: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["rainfall"][0],
        le=DOMAIN_BOUNDS["rainfall"][1],
    )
    top_k: int = Field(default=3, ge=1, le=22)
    advisory_context: AdvisoryContextInput | None = None


class CropRecommendationItem(BaseModel):
    """Ranked crop recommendation and probability."""

    rank: int
    crop: str
    probability: float


class PredictResponse(BaseModel):
    """Crop recommendation prediction response."""

    recommended_crop: str
    confidence: float
    top_recommendations: list[CropRecommendationItem]
    validated_inputs: dict[str, float]
    model_info: dict[str, Any]
    advisory: dict[str, Any] | None = None


class PredictFromSensorRequest(BaseModel):
    """
    Prediction request combining the latest stored SQLite sensor reading
    (N, P, K, temperature, humidity) with explicit user-provided 'ph' and 'rainfall'.
    """

    model_config = ConfigDict(extra="forbid")

    device_id: str | None = Field(default=None, min_length=1, max_length=128)
    ph: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["ph"][0],
        le=DOMAIN_BOUNDS["ph"][1],
    )
    rainfall: StrictFiniteFloat = Field(
        ...,
        ge=DOMAIN_BOUNDS["rainfall"][0],
        le=DOMAIN_BOUNDS["rainfall"][1],
    )
    top_k: StrictInt = Field(default=3, ge=1, le=22)
    ph_source: str | None = Field(default=None, max_length=128)
    include_geospatial_context: bool = False

    @model_validator(mode="after")
    def strip_optional_strings(self) -> PredictFromSensorRequest:
        if self.device_id is not None:
            self.device_id = self.device_id.strip()
            if not self.device_id:
                raise ValueError("device_id cannot be blank when provided.")
        if self.ph_source is not None:
            self.ph_source = self.ph_source.strip() or None
        return self


class SourceSensorMetadata(BaseModel):
    """Traceability metadata for the stored sensor reading used in prediction."""

    id: int
    device_id: str
    recorded_at: str | None = None
    received_at: str
    soil_moisture: float | None = None
    tds: float | None = None


class PredictFromSensorResponse(PredictResponse):
    """Crop prediction response linked to its source SQLite sensor reading."""

    source_sensor_reading: SourceSensorMetadata


class HealthResponse(BaseModel):
    """Backend health, ML artifact readiness, and geospatial availability status."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    preprocessor_loaded: bool
    database_ready: bool
    geospatial_summary_available: bool
    water_map_available: bool
    ph_required_for_prediction: bool = True
    hardware_limitations: list[str] = Field(default_factory=list)


class MonthlyGeospatialRecord(BaseModel):
    """Single month record from 07_monthly_geospatial_summary.csv."""

    date: str
    sar_water_sq_km: float | None = None
    s2_mndwi_water_sq_km: float | None = None
    rainfall_mm: float | None = None
    era5_runoff_proxy_mm: float | None = None


class GeospatialSummaryResponse(BaseModel):
    """Read-only monthly geospatial summary response with explicit proxy disclaimer."""

    study_area: str
    source_file: str
    runoff_proxy_disclaimer: str
    total_records: int
    records: list[MonthlyGeospatialRecord]
