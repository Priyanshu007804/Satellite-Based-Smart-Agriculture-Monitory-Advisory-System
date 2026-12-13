"""Separate advisory scaffold for future IoT soil moisture, TDS, rainfall, and satellite context integration.

This module intentionally avoids inventing unverified agricultural thresholds or
unsupported scientific claims. Threshold-based rules only run if calibrated
thresholds are explicitly provided by the caller/agronomy configuration.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GEOSPATIAL_OUTPUTS_DIR = REPO_ROOT / "GeoSpatial Data modelling" / "outputs"


@dataclass(frozen=True)
class AdvisoryContext:
    """Optional field-sensor and satellite context for post-prediction advisory."""

    soil_moisture: float | None = None
    tds: float | None = None
    rainfall_mm: float | None = None
    sar_water_sq_km: float | None = None
    s2_mndwi_water_sq_km: float | None = None
    era5_runoff_proxy_mm: float | None = None
    context_date: str | None = None
    ph_source: str | None = None


@dataclass(frozen=True)
class ThresholdRange:
    """Caller-supplied calibrated min/max range for an environmental metric."""

    min_value: float | None = None
    max_value: float | None = None
    unit: str = ""
    reference_source: str = ""


@dataclass(frozen=True)
class AdvisoryThresholds:
    """Optional calibrated threshold registry (none assumed by default)."""

    soil_moisture: ThresholdRange | None = None
    tds: ThresholdRange | None = None
    rainfall_mm: ThresholdRange | None = None
    era5_runoff_proxy_mm: ThresholdRange | None = None


@dataclass
class AdvisoryReport:
    """Structured advisory output designed for future backend integration."""

    status: str
    crop: str
    observed_context: dict[str, Any]
    missing_context_inputs: list[str]
    rule_evaluations: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_optional_non_negative(name: str, value: Any) -> float | None:
    """Validate optional context telemetry as a finite non-negative float."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Advisory context field '{name}' cannot be a boolean.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Advisory context field '{name}' must be numeric, got {value!r}."
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(
            f"Advisory context field '{name}' must be finite, got {value!r}."
        )
    if numeric < 0.0:
        raise ValueError(
            f"Advisory context field '{name}' cannot be negative, got {numeric}."
        )
    return numeric


def load_latest_geospatial_context(
    geospatial_outputs_dir: str | Path = DEFAULT_GEOSPATIAL_OUTPUTS_DIR,
) -> dict[str, Any] | None:
    """
    Read the latest available regional satellite/rainfall-runoff summary from the
    teammate's GeoSpatial Data modelling outputs (strictly read-only).
    Returns None if the external outputs directory is unavailable.
    """
    out_dir = Path(geospatial_outputs_dir)
    daily_csv = out_dir / "05_daily_rainfall_runoff.csv"
    monthly_csv = out_dir / "07_monthly_geospatial_summary.csv"

    if not daily_csv.exists() and not monthly_csv.exists():
        return None

    context: dict[str, Any] = {
        "source_dir": str(out_dir),
        "runoff_proxy_disclaimer": (
            "era5_runoff_proxy_mm is an ERA5-Land reanalysis model proxy, "
            "not measured river discharge."
        ),
    }

    if daily_csv.exists():
        df_daily = pd.read_csv(daily_csv)
        if not df_daily.empty:
            latest_daily = df_daily.iloc[-1]
            context["latest_daily"] = {
                "date": str(latest_daily["date"]),
                "rainfall_mm": float(latest_daily["rainfall_mm"]),
                "era5_runoff_proxy_mm": float(latest_daily["era5_runoff_proxy_mm"]),
            }

    if monthly_csv.exists():
        df_monthly = pd.read_csv(monthly_csv)
        if not df_monthly.empty:
            valid_sar = df_monthly.dropna(subset=["sar_water_sq_km"])
            if not valid_sar.empty:
                latest_sar = valid_sar.iloc[-1]
                context["latest_monthly_water"] = {
                    "date": str(latest_sar["date"]),
                    "sar_water_sq_km": float(latest_sar["sar_water_sq_km"]),
                    "s2_mndwi_water_sq_km": (
                        None
                        if pd.isna(latest_sar["s2_mndwi_water_sq_km"])
                        else float(latest_sar["s2_mndwi_water_sq_km"])
                    ),
                }

    return context


def _evaluate_threshold(
    metric_name: str,
    value: float,
    threshold: ThresholdRange,
) -> dict[str, Any]:
    """Evaluate a metric against a caller-supplied ThresholdRange."""
    status = "within_range"
    if threshold.min_value is not None and value < threshold.min_value:
        status = "below_minimum"
    elif threshold.max_value is not None and value > threshold.max_value:
        status = "above_maximum"

    return {
        "metric": metric_name,
        "observed_value": value,
        "unit": threshold.unit,
        "min_value": threshold.min_value,
        "max_value": threshold.max_value,
        "status": status,
        "reference_source": threshold.reference_source,
    }


def generate_advisory(
    recommended_crop: str,
    context: AdvisoryContext | Mapping[str, Any] | None = None,
    thresholds: AdvisoryThresholds | None = None,
) -> AdvisoryReport:
    """
    Build a structured advisory report for a predicted crop.

    When calibrated thresholds are not supplied, this returns observed sensor and
    satellite context cleanly without fabricating agronomic thresholds.
    """
    if context is None:
        ctx = AdvisoryContext()
    elif isinstance(context, AdvisoryContext):
        ctx = context
    else:
        ctx = AdvisoryContext(
            soil_moisture=context.get("soil_moisture"),
            tds=context.get("tds"),
            rainfall_mm=context.get("rainfall_mm"),
            sar_water_sq_km=context.get("sar_water_sq_km"),
            s2_mndwi_water_sq_km=context.get("s2_mndwi_water_sq_km"),
            era5_runoff_proxy_mm=context.get("era5_runoff_proxy_mm"),
            context_date=context.get("context_date"),
            ph_source=context.get("ph_source"),
        )

    validated = {
        "soil_moisture": _validate_optional_non_negative("soil_moisture", ctx.soil_moisture),
        "tds": _validate_optional_non_negative("tds", ctx.tds),
        "rainfall_mm": _validate_optional_non_negative("rainfall_mm", ctx.rainfall_mm),
        "sar_water_sq_km": _validate_optional_non_negative("sar_water_sq_km", ctx.sar_water_sq_km),
        "s2_mndwi_water_sq_km": _validate_optional_non_negative(
            "s2_mndwi_water_sq_km", ctx.s2_mndwi_water_sq_km
        ),
        "era5_runoff_proxy_mm": _validate_optional_non_negative(
            "era5_runoff_proxy_mm", ctx.era5_runoff_proxy_mm
        ),
    }

    observed_context: dict[str, Any] = {
        key: val for key, val in validated.items() if val is not None
    }
    if ctx.context_date is not None:
        observed_context["context_date"] = str(ctx.context_date)
    if ctx.ph_source is not None:
        observed_context["ph_source"] = str(ctx.ph_source)

    missing_context = [key for key, val in validated.items() if val is None]

    rule_evaluations: list[dict[str, Any]] = []
    notes: list[str] = []

    if validated["era5_runoff_proxy_mm"] is not None:
        notes.append(
            "era5_runoff_proxy_mm represents an ERA5-Land reanalysis model proxy, "
            "not measured river discharge."
        )

    if thresholds is None:
        status = "pending_domain_thresholds"
        notes.append(
            "No calibrated agronomic thresholds were configured; returning observed "
            "context only without inventing thresholds."
        )
    else:
        threshold_map = {
            "soil_moisture": thresholds.soil_moisture,
            "tds": thresholds.tds,
            "rainfall_mm": thresholds.rainfall_mm,
            "era5_runoff_proxy_mm": thresholds.era5_runoff_proxy_mm,
        }
        for metric_name, threshold_cfg in threshold_map.items():
            obs_val = validated.get(metric_name)
            if threshold_cfg is not None and obs_val is not None:
                rule_evaluations.append(
                    _evaluate_threshold(metric_name, obs_val, threshold_cfg)
                )
        status = "evaluated" if rule_evaluations else "pending_context_inputs"

    return AdvisoryReport(
        status=status,
        crop=recommended_crop,
        observed_context=observed_context,
        missing_context_inputs=missing_context,
        rule_evaluations=rule_evaluations,
        notes=notes,
    )
