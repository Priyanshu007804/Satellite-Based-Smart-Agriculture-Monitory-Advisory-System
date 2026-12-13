"""FastAPI application for the Satellite-Integrated IoT Smart Farming Advisory Backend."""

from __future__ import annotations

import json
import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

CROP_ML_ROOT = Path(__file__).resolve().parent.parent
if str(CROP_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(CROP_ML_ROOT))

from Backend.config import Settings, get_settings
from Backend.schemas import (
    GeospatialSummaryResponse,
    HealthResponse,
    MonthlyGeospatialRecord,
    PredictFromSensorRequest,
    PredictFromSensorResponse,
    PredictRequest,
    PredictResponse,
    SensorIngestRequest,
    SensorReadingResponse,
    SourceSensorMetadata,
)
from Backend.storage import SensorStorage
from ML.advisory import AdvisoryContext, load_latest_geospatial_context
from ML.predictor import CropPredictionInputError, CropPredictor

RUNOFF_PROXY_DISCLAIMER = (
    "era5_runoff_proxy_mm is an ERA5-Land reanalysis model PROXY, "
    "not measured river discharge from a physical gauge station."
)


def _build_advisory_context(
    *,
    geospatial_outputs_dir: Path,
    soil_moisture: float | None,
    tds: float | None,
    rainfall_mm: float | None,
    ph_source: str | None,
    include_geospatial_context: bool,
) -> AdvisoryContext:
    """Assemble an AdvisoryContext from sensor telemetry and optional read-only geospatial data."""
    geo_ctx: dict[str, Any] | None = (
        load_latest_geospatial_context(geospatial_outputs_dir)
        if include_geospatial_context
        else None
    )
    latest_daily = (geo_ctx or {}).get("latest_daily", {})
    latest_water = (geo_ctx or {}).get("latest_monthly_water", {})
    return AdvisoryContext(
        soil_moisture=soil_moisture,
        tds=tds,
        rainfall_mm=(
            rainfall_mm if rainfall_mm is not None else latest_daily.get("rainfall_mm")
        ),
        sar_water_sq_km=latest_water.get("sar_water_sq_km"),
        s2_mndwi_water_sq_km=latest_water.get("s2_mndwi_water_sq_km"),
        era5_runoff_proxy_mm=latest_daily.get("era5_runoff_proxy_mm"),
        context_date=latest_daily.get("date") or latest_water.get("date"),
        ph_source=ph_source,
    )


def _sanitize_validation_errors(obj: Any) -> Any:
    """Convert non-finite floats and Exception values so 422 JSON serialization never fails."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_validation_errors(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_validation_errors(item) for item in obj]
    return obj


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        storage = SensorStorage(cfg.database_path)
        storage.init_db()
        application.state.settings = cfg
        application.state.storage = storage

        try:
            application.state.predictor = CropPredictor(
                model_path=cfg.model_path,
                preprocessor_path=cfg.preprocessor_path,
                metadata_path=cfg.metadata_path,
            )
            application.state.model_load_error = None
        except Exception as exc:
            application.state.predictor = None
            application.state.model_load_error = str(exc)

        yield

    application = FastAPI(
        title=cfg.app_title,
        version=cfg.app_version,
        description=(
            "Sensor ingestion, Crop Recommendation ML inference, and read-only "
            "geospatial context API for Haldia, Purba Medinipur, West Bengal."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized = _sanitize_validation_errors(exc.errors())
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": jsonable_encoder(sanitized)},
        )

    @application.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health_check(request: Request) -> HealthResponse:
        app_cfg: Settings = request.app.state.settings
        storage: SensorStorage = request.app.state.storage
        predictor: CropPredictor | None = request.app.state.predictor

        db_ready = storage.check_health()
        model_loaded = predictor is not None
        preprocessor_loaded = (
            predictor is not None and predictor.feature_pipeline is not None
        )
        model_name = (
            predictor.metadata.get("best_model_name")
            if predictor is not None
            else None
        )
        summary_available = app_cfg.monthly_geospatial_csv.exists()
        water_map_available = app_cfg.water_map_geojson.exists()

        is_healthy = model_loaded and preprocessor_loaded and db_ready
        limitations = [
            "Hardware pH sensor is not assumed; 'ph' remains mandatory on /api/predict until a valid pH data source is established.",
            RUNOFF_PROXY_DISCLAIMER,
        ]
        if request.app.state.model_load_error:
            limitations.append(
                f"Model load error: {request.app.state.model_load_error}"
            )

        return HealthResponse(
            status="healthy" if is_healthy else "degraded",
            model_loaded=model_loaded,
            model_name=model_name,
            preprocessor_loaded=preprocessor_loaded,
            database_ready=db_ready,
            geospatial_summary_available=summary_available,
            water_map_available=water_map_available,
            ph_required_for_prediction=True,
            hardware_limitations=limitations,
        )

    @application.post(
        "/api/sensors/ingest",
        response_model=SensorReadingResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Sensors"],
    )
    def ingest_sensor_reading(
        payload: SensorIngestRequest, request: Request
    ) -> SensorReadingResponse:
        storage: SensorStorage = request.app.state.storage
        return storage.insert_reading(payload)

    @application.get(
        "/api/sensors/latest",
        response_model=SensorReadingResponse,
        tags=["Sensors"],
    )
    def get_latest_sensor_reading(
        request: Request,
        device_id: str | None = Query(default=None, min_length=1, max_length=128),
    ) -> SensorReadingResponse:
        storage: SensorStorage = request.app.state.storage
        reading = storage.get_latest_reading(device_id=device_id)
        if reading is None:
            detail = (
                f"No sensor readings found for device_id '{device_id}'."
                if device_id
                else "No sensor readings have been stored yet."
            )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
        return reading

    @application.post(
        "/api/predict",
        response_model=PredictResponse,
        tags=["ML Prediction"],
    )
    def predict_crop_endpoint(
        payload: PredictRequest, request: Request
    ) -> PredictResponse:
        app_cfg: Settings = request.app.state.settings
        predictor: CropPredictor | None = request.app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Crop recommendation model is not loaded.",
            )

        ml_features = {
            "N": payload.N,
            "P": payload.P,
            "K": payload.K,
            "temperature": payload.temperature,
            "humidity": payload.humidity,
            "ph": payload.ph,
            "rainfall": payload.rainfall,
        }

        advisory_ctx: AdvisoryContext | None = None
        if payload.advisory_context is not None:
            ctx_in = payload.advisory_context
            advisory_ctx = _build_advisory_context(
                geospatial_outputs_dir=app_cfg.geospatial_outputs_dir,
                soil_moisture=ctx_in.soil_moisture,
                tds=ctx_in.tds,
                rainfall_mm=ctx_in.rainfall_mm,
                ph_source=ctx_in.ph_source,
                include_geospatial_context=ctx_in.include_geospatial_context,
            )

        try:
            result = predictor.predict(
                ml_features,
                top_k=payload.top_k,
                advisory_context=advisory_ctx,
            )
        except CropPredictionInputError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors,
            ) from exc

        return PredictResponse(**result.to_dict())

    @application.post(
        "/api/predict/from-latest-sensor",
        response_model=PredictFromSensorResponse,
        tags=["ML Prediction"],
    )
    def predict_from_latest_sensor_endpoint(
        payload: PredictFromSensorRequest, request: Request
    ) -> PredictFromSensorResponse:
        app_cfg: Settings = request.app.state.settings
        storage: SensorStorage = request.app.state.storage
        predictor: CropPredictor | None = request.app.state.predictor

        if predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Crop recommendation model is not loaded.",
            )

        reading = storage.get_latest_reading(device_id=payload.device_id)
        if reading is None:
            detail = (
                f"No sensor readings found for device_id '{payload.device_id}'."
                if payload.device_id
                else "No sensor readings have been stored yet."
            )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)

        sensor_feature_values = {
            "N": reading.N,
            "P": reading.P,
            "K": reading.K,
            "temperature": reading.temperature,
            "humidity": reading.humidity,
        }
        missing_sensor_fields = [
            field_name
            for field_name, val in sensor_feature_values.items()
            if val is None
        ]
        if missing_sensor_fields:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Latest sensor reading (id={reading.id}, device_id='{reading.device_id}') "
                    f"is missing required sensor measurement(s): {', '.join(missing_sensor_fields)}."
                ),
            )

        ml_features = {
            "N": sensor_feature_values["N"],
            "P": sensor_feature_values["P"],
            "K": sensor_feature_values["K"],
            "temperature": sensor_feature_values["temperature"],
            "humidity": sensor_feature_values["humidity"],
            "ph": payload.ph,
            "rainfall": payload.rainfall,
        }

        advisory_ctx: AdvisoryContext | None = None
        if (
            reading.soil_moisture is not None
            or reading.tds is not None
            or payload.include_geospatial_context
            or payload.ph_source is not None
        ):
            advisory_ctx = _build_advisory_context(
                geospatial_outputs_dir=app_cfg.geospatial_outputs_dir,
                soil_moisture=reading.soil_moisture,
                tds=reading.tds,
                rainfall_mm=payload.rainfall,
                ph_source=payload.ph_source,
                include_geospatial_context=payload.include_geospatial_context,
            )

        try:
            result = predictor.predict(
                ml_features,
                top_k=payload.top_k,
                advisory_context=advisory_ctx,
            )
        except CropPredictionInputError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors,
            ) from exc

        source_meta = SourceSensorMetadata(
            id=reading.id,
            device_id=reading.device_id,
            recorded_at=reading.recorded_at,
            received_at=reading.received_at,
            soil_moisture=reading.soil_moisture,
            tds=reading.tds,
        )
        return PredictFromSensorResponse(
            **result.to_dict(),
            source_sensor_reading=source_meta,
        )

    @application.get(
        "/api/geospatial/summary",
        response_model=GeospatialSummaryResponse,
        tags=["Geospatial"],
    )
    def get_geospatial_summary(
        request: Request,
        limit: int | None = Query(default=None, ge=1, le=500),
    ) -> GeospatialSummaryResponse:
        app_cfg: Settings = request.app.state.settings
        csv_path = app_cfg.monthly_geospatial_csv
        if not csv_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Monthly geospatial summary CSV not found at {csv_path}.",
            )

        df = pd.read_csv(csv_path)
        if limit is not None:
            df = df.tail(limit)

        def _clean_float(val: Any) -> float | None:
            return None if pd.isna(val) else float(val)

        records = [
            MonthlyGeospatialRecord(
                date=str(row["date"]),
                sar_water_sq_km=_clean_float(row.get("sar_water_sq_km")),
                s2_mndwi_water_sq_km=_clean_float(row.get("s2_mndwi_water_sq_km")),
                rainfall_mm=_clean_float(row.get("rainfall_mm")),
                era5_runoff_proxy_mm=_clean_float(row.get("era5_runoff_proxy_mm")),
            )
            for _, row in df.iterrows()
        ]

        return GeospatialSummaryResponse(
            study_area="Haldia, Purba Medinipur, West Bengal",
            source_file=csv_path.name,
            runoff_proxy_disclaimer=RUNOFF_PROXY_DISCLAIMER,
            total_records=len(records),
            records=records,
        )

    @application.get("/api/geospatial/water-map", tags=["Geospatial"])
    def get_geospatial_water_map(request: Request) -> JSONResponse:
        app_cfg: Settings = request.app.state.settings
        geojson_path = app_cfg.water_map_geojson
        if not geojson_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Haldia water map GeoJSON not found at {geojson_path}.",
            )

        geojson_data = json.loads(geojson_path.read_text(encoding="utf-8"))
        return JSONResponse(content=geojson_data, media_type="application/geo+json")

    return application


app = create_app()
