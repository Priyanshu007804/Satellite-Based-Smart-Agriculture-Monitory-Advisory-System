"""Reusable dataset inspection and leakage-free preprocessing pipeline for Crop Recommendation ML."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

FEATURE_COLUMNS: tuple[str, ...] = (
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
)
TARGET_COLUMN: str = "label"

# Physical / agricultural plausibility bounds used for diagnostics and inference checks.
# Valid observations outside global IQR bounds are intentionally preserved during training.
DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 300.0),
    "P": (0.0, 300.0),
    "K": (0.0, 400.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 1000.0),
}

DEFAULT_DATASET_PATH: Path = (
    Path(__file__).resolve().parent.parent / "Dataset" / "Crop_recommendation.csv"
)


@dataclass
class PreparedDatasets:
    """Container holding leakage-free train/test splits and fitted preprocessors."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    y_train_labels: pd.Series
    y_test_labels: pd.Series
    feature_pipeline: Pipeline
    label_encoder: LabelEncoder
    feature_names: tuple[str, ...] = FEATURE_COLUMNS


def load_dataset(csv_path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the crop recommendation CSV without modifying the source file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    validate_dataset(df)
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Verify schema, non-emptiness, numeric feature types, and non-empty target labels."""
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    expected_cols = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Feature column '{col}' must be numeric, got {df[col].dtype}.")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'label' contains missing values.")

    if (df[TARGET_COLUMN].astype(str).str.strip() == "").any():
        raise ValueError("Target column 'label' contains empty strings.")


def analyze_outliers_iqr(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """
    Diagnose univariate IQR outliers and domain-bound violations without deleting rows.

    In agricultural data, high-K crops (e.g., grapes, apple) or high-rainfall crops
    (e.g., rice, jute, coconut) naturally sit in the distribution tails and must be kept.
    """
    summary: dict[str, dict[str, Any]] = {}
    for col in FEATURE_COLUMNS:
        series = df[col]
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        iqr_mask = (series < lower_fence) | (series > upper_fence)
        low_bound, high_bound = DOMAIN_BOUNDS[col]
        domain_mask = (series < low_bound) | (series > high_bound)

        outlier_crops = (
            df.loc[iqr_mask, TARGET_COLUMN].value_counts().to_dict()
            if iqr_mask.any()
            else {}
        )

        summary[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_fence": round(lower_fence, 4),
            "upper_fence": round(upper_fence, 4),
            "iqr_outlier_count": int(iqr_mask.sum()),
            "iqr_outlier_pct": round(float(iqr_mask.mean() * 100.0), 2),
            "domain_violation_count": int(domain_mask.sum()),
            "outlier_crops": outlier_crops,
        }
    return summary


def analyze_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Produce a comprehensive inspection summary of types, distributions, classes, and outliers."""
    validate_dataset(df)

    feature_stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        s = df[col]
        feature_stats[col] = {
            "min": round(float(s.min()), 4),
            "p25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "p75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4),
            "skew": round(float(s.skew()), 4),
        }

    class_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict()

    return {
        "num_rows": int(len(df)),
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "num_classes": int(df[TARGET_COLUMN].nunique()),
        "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "feature_distributions": feature_stats,
        "outlier_analysis": analyze_outliers_iqr(df),
    }


def build_feature_pipeline(scaler_type: str = "standard") -> Pipeline:
    """
    Build an unfitted Scikit-learn preprocessing pipeline for the 7 numeric features.

    Supports:
    - 'standard': Median imputation + StandardScaler (zero mean, unit variance)
    - 'robust':   Median imputation + RobustScaler (median/IQR, resilient to tail values)
    - 'none':     Median imputation only (useful for scale-invariant tree ensembles)
    """
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]

    if scaler_type == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler_type == "robust":
        steps.append(("scaler", RobustScaler()))
    elif scaler_type == "none":
        pass
    else:
        raise ValueError(
            f"Unsupported scaler_type '{scaler_type}'. Choose 'standard', 'robust', or 'none'."
        )

    return Pipeline(steps=steps)


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into train/test sets BEFORE fitting any transformers
    to prevent data leakage.
    """
    validate_dataset(df)
    X = df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = df[TARGET_COLUMN].astype(str).str.strip().copy()

    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    return X_train, X_test, y_train, y_test


def prepare_datasets(
    csv_path: str | Path = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    scaler_type: str = "standard",
) -> PreparedDatasets:
    """
    Load the dataset, perform a stratified train/test split, and fit preprocessing
    exclusively on the training split so zero test statistics leak into training.
    """
    df = load_dataset(csv_path)
    X_train_raw, X_test_raw, y_train_labels, y_test_labels = split_dataset(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )

    feature_pipeline = build_feature_pipeline(scaler_type=scaler_type)
    X_train_arr = feature_pipeline.fit_transform(X_train_raw)
    X_test_arr = feature_pipeline.transform(X_test_raw)

    X_train = pd.DataFrame(
        X_train_arr, columns=list(FEATURE_COLUMNS), index=X_train_raw.index
    )
    X_test = pd.DataFrame(
        X_test_arr, columns=list(FEATURE_COLUMNS), index=X_test_raw.index
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_labels)
    y_test = label_encoder.transform(y_test_labels)

    return PreparedDatasets(
        X_train=X_train,
        X_test=X_test,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        y_train=y_train,
        y_test=y_test,
        y_train_labels=y_train_labels,
        y_test_labels=y_test_labels,
        feature_pipeline=feature_pipeline,
        label_encoder=label_encoder,
    )


def format_inference_features(
    inputs: Mapping[str, float] | Sequence[Mapping[str, float]] | pd.DataFrame,
) -> pd.DataFrame:
    """Validate and order raw inference inputs into a DataFrame matching FEATURE_COLUMNS."""
    if isinstance(inputs, pd.DataFrame):
        frame = inputs.copy()
    elif isinstance(inputs, Mapping):
        frame = pd.DataFrame([dict(inputs)])
    else:
        frame = pd.DataFrame([dict(row) for row in inputs])

    missing = [col for col in FEATURE_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Inference input missing required features: {missing}")

    ordered = frame.loc[:, list(FEATURE_COLUMNS)].astype(float)
    return ordered


def preprocess_inference_inputs(
    inputs: Mapping[str, float] | Sequence[Mapping[str, float]] | pd.DataFrame,
    feature_pipeline: Pipeline,
) -> pd.DataFrame:
    """Transform new sensor/weather observations using an already-fitted pipeline."""
    ordered = format_inference_features(inputs)
    transformed = feature_pipeline.transform(ordered)
    return pd.DataFrame(transformed, columns=list(FEATURE_COLUMNS), index=ordered.index)


def save_preprocessor_bundle(
    feature_pipeline: Pipeline,
    label_encoder: LabelEncoder,
    output_path: str | Path,
) -> Path:
    """Persist fitted preprocessing pipeline and label encoder for inference/training reuse."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "feature_pipeline": feature_pipeline,
        "label_encoder": label_encoder,
        "feature_names": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
    }
    joblib.dump(bundle, path)
    return path


def load_preprocessor_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Load a previously saved preprocessing pipeline and label encoder bundle."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor bundle not found: {path}")
    return joblib.load(path)


def _print_report(
    inspection: dict[str, Any],
    prepared: PreparedDatasets,
    scaler_type: str,
) -> None:
    """Print a structured preprocessing verification summary to stdout."""
    print("=== Crop Recommendation Dataset Preprocessing Report ===")
    print(f"Rows x Columns : {inspection['num_rows']} x {inspection['num_columns']}")
    print(f"Input Features : {', '.join(FEATURE_COLUMNS)}")
    print(f"Target Column  : {TARGET_COLUMN} ({inspection['num_classes']} unique classes)")
    print(f"Missing Values : {sum(inspection['missing_values'].values())} total")
    print(f"Duplicate Rows : {inspection['duplicate_rows']}")

    print("\n--- Data Types ---")
    for col, dtype in inspection["dtypes"].items():
        print(f"  {col:12s}: {dtype}")

    print("\n--- Feature Distributions ---")
    for col, stats in inspection["feature_distributions"].items():
        print(
            f"  {col:12s}: min={stats['min']:8.3f} | p25={stats['p25']:8.3f} | "
            f"med={stats['median']:8.3f} | p75={stats['p75']:8.3f} | "
            f"max={stats['max']:8.3f} | mean={stats['mean']:8.3f} | "
            f"std={stats['std']:7.3f} | skew={stats['skew']:6.3f}"
        )

    print("\n--- IQR Outlier Diagnostics (Observations Retained) ---")
    for col, info in inspection["outlier_analysis"].items():
        print(
            f"  {col:12s}: fence=[{info['lower_fence']:7.2f}, {info['upper_fence']:7.2f}] | "
            f"iqr_outliers={info['iqr_outlier_count']:3d} ({info['iqr_outlier_pct']:5.2f}%) | "
            f"domain_violations={info['domain_violation_count']}"
        )

    counts = set(inspection["class_distribution"].values())
    print(
        f"\n--- Class Balance ---\n"
        f"  Classes={inspection['num_classes']}, samples_per_class={sorted(counts)}"
    )

    print(
        f"\n--- Leakage-Free Split & Pipeline Verification (scaler={scaler_type}) ---\n"
        f"  X_train shape : {prepared.X_train.shape} | y_train shape : {prepared.y_train.shape}\n"
        f"  X_test  shape : {prepared.X_test.shape} | y_test  shape : {prepared.y_test.shape}\n"
        f"  Train class counts min/max : "
        f"{int(pd.Series(prepared.y_train).value_counts().min())}/"
        f"{int(pd.Series(prepared.y_train).value_counts().max())}\n"
        f"  Test  class counts min/max : "
        f"{int(pd.Series(prepared.y_test).value_counts().min())}/"
        f"{int(pd.Series(prepared.y_test).value_counts().max())}"
    )

    train_means = prepared.X_train.mean().round(6).to_dict()
    train_stds = prepared.X_train.std(ddof=0).round(6).to_dict()
    print(f"  Scaled X_train means (approx 0): {train_means}")
    print(f"  Scaled X_train stds  (approx 1): {train_stds}")

    sample_input = prepared.X_test_raw.iloc[[0]].to_dict(orient="records")[0]
    transformed_sample = preprocess_inference_inputs(sample_input, prepared.feature_pipeline)
    print(f"  Single-sample inference transform shape: {transformed_sample.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect and verify the Crop Recommendation preprocessing pipeline."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to Crop_recommendation.csv",
    )
    parser.add_argument(
        "--scaler",
        choices=["standard", "robust", "none"],
        default="standard",
        help="Feature scaling strategy for pipeline verification.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of dataset reserved for test split.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON inspection summary.",
    )
    args = parser.parse_args()

    df = load_dataset(args.csv)
    inspection = analyze_dataset(df)
    prepared = prepare_datasets(
        csv_path=args.csv,
        test_size=args.test_size,
        random_state=42,
        scaler_type=args.scaler,
    )
    _print_report(inspection, prepared, scaler_type=args.scaler)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(inspection, indent=2), encoding="utf-8")
        print(f"\nSaved JSON inspection summary to: {args.json_out}")


if __name__ == "__main__":
    main()
