"""Configuration settings and read-only path definitions for the Crop Recommendation Backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

CROP_ML_ROOT: Path = Path(__file__).resolve().parent.parent
REPO_ROOT: Path = CROP_ML_ROOT.parent


def _parse_cors_origins(raw: str | None) -> list[str]:
    """Parse comma-separated CORS origins from environment variable."""
    if not raw:
        return [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://localhost:8000",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:8000",
        ]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    """Centralized backend configuration paths and CORS settings."""

    app_title: str = "Satellite-Integrated IoT Smart Farming Advisory API"
    app_version: str = "1.0.0"

    model_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "AGRO_MODEL_PATH",
                str(CROP_ML_ROOT / "models" / "best_crop_model.joblib"),
            )
        )
    )
    preprocessor_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "AGRO_PREPROCESSOR_PATH",
                str(CROP_ML_ROOT / "models" / "preprocessor.joblib"),
            )
        )
    )
    metadata_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "AGRO_METADATA_PATH",
                str(CROP_ML_ROOT / "models" / "model_metadata.json"),
            )
        )
    )
    database_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "AGRO_DATABASE_PATH",
                str(CROP_ML_ROOT / "Backend" / "data" / "sensor_readings.db"),
            )
        )
    )

    geospatial_outputs_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "AGRO_GEOSPATIAL_DIR",
                str(REPO_ROOT / "GeoSpatial Data modelling" / "outputs"),
            )
        )
    )

    cors_origins: list[str] = field(
        default_factory=lambda: _parse_cors_origins(os.environ.get("AGRO_CORS_ORIGINS"))
    )

    @property
    def monthly_geospatial_csv(self) -> Path:
        return self.geospatial_outputs_dir / "07_monthly_geospatial_summary.csv"

    @property
    def water_map_geojson(self) -> Path:
        return self.geospatial_outputs_dir / "07_haldia_water_map.geojson"

    @property
    def study_area_geojson(self) -> Path:
        return self.geospatial_outputs_dir / "07_haldia_study_area.geojson"


def get_settings() -> Settings:
    """Return a Settings instance reflecting current environment variables."""
    return Settings()
