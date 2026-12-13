"""Model training, stratified CV tuning, comparison, and export for Crop Recommendation ML."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.evaluate import compute_classification_metrics, save_evaluation_artifacts
from ML.preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_feature_pipeline,
    load_dataset,
    save_preprocessor_bundle,
    split_dataset,
)

RANDOM_STATE = 42
CV_SPLITS = 5
TEST_SIZE = 0.2

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "evaluation"


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a candidate classification algorithm."""

    name: str
    scaler_type: str
    estimator: Any
    param_grid: dict[str, list[Any]]


def get_candidate_models(random_state: int = RANDOM_STATE) -> list[ModelSpec]:
    """
    Define the 4 classification algorithms with algorithm-appropriate preprocessing
    and compact hyperparameter search grids.
    """
    return [
        ModelSpec(
            name="Random Forest",
            scaler_type="none",
            estimator=RandomForestClassifier(random_state=random_state, n_jobs=-1),
            param_grid={
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 12, 20],
                "classifier__min_samples_split": [2, 5],
            },
        ),
        ModelSpec(
            name="Decision Tree",
            scaler_type="none",
            estimator=DecisionTreeClassifier(random_state=random_state),
            param_grid={
                "classifier__criterion": ["gini", "entropy"],
                "classifier__max_depth": [None, 10, 15, 20],
                "classifier__min_samples_split": [2, 5, 10],
            },
        ),
        ModelSpec(
            name="K-Nearest Neighbors",
            scaler_type="standard",
            estimator=KNeighborsClassifier(),
            param_grid={
                "classifier__n_neighbors": [3, 5, 7, 9, 11],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [1, 2],
            },
        ),
        ModelSpec(
            name="Support Vector Machine",
            scaler_type="standard",
            estimator=SVC(probability=True, random_state=random_state),
            param_grid={
                "classifier__C": [0.1, 1.0, 10.0, 50.0],
                "classifier__kernel": ["rbf", "linear"],
                "classifier__gamma": ["scale", "auto"],
            },
        ),
    ]


def train_and_select_models(
    csv_path: str | Path = DEFAULT_DATASET_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    evaluation_dir: str | Path = DEFAULT_EVALUATION_DIR,
    test_size: float = TEST_SIZE,
    cv_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Execute the complete leakage-free training, CV tuning, model selection,
    untouched test-set evaluation, and artifact saving pipeline.
    """
    # 1. Load dataset and split BEFORE fitting any preprocessing or tuning.
    df = load_dataset(csv_path)
    X_train_raw, X_test_raw, y_train_labels, y_test_labels = split_dataset(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_labels)
    y_test = label_encoder.transform(y_test_labels)
    class_names = [str(c) for c in label_encoder.classes_]

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, dict[str, Any]] = {}

    print("=== Training & 5-Fold Stratified CV Tuning (Train Split Only) ===")
    print(f"Train samples: {len(X_train_raw)} | Untouched Test samples: {len(X_test_raw)}")

    # 2. Tune each algorithm strictly on training folds using GridSearchCV.
    for spec in get_candidate_models(random_state=random_state):
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_feature_pipeline(scaler_type=spec.scaler_type)),
                ("classifier", spec.estimator),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec.param_grid,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            refit="accuracy",
            n_jobs=-1,
            return_train_score=False,
        )
        search.fit(X_train_raw, y_train)

        best_idx = int(search.best_index_)
        cv_acc = float(search.cv_results_["mean_test_accuracy"][best_idx])
        cv_acc_std = float(search.cv_results_["std_test_accuracy"][best_idx])
        cv_f1 = float(search.cv_results_["mean_test_f1_macro"][best_idx])

        # Clean parameter names for readability (strip 'classifier__' prefix)
        clean_params = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }

        fitted_models[spec.name] = {
            "pipeline": search.best_estimator_,
            "scaler_type": spec.scaler_type,
            "best_params": clean_params,
            "cv_accuracy": cv_acc,
            "cv_accuracy_std": cv_acc_std,
            "cv_f1_macro": cv_f1,
        }

        print(
            f"  {spec.name:23s} | scaler={spec.scaler_type:8s} | "
            f"CV Acc={cv_acc:.4f} (±{cv_acc_std:.4f}) | CV F1={cv_f1:.4f} | "
            f"Params={clean_params}"
        )

    # 3. Select best model strictly from training CV scores (never from test set).
    best_model_name = max(
        fitted_models.keys(),
        key=lambda name: (
            fitted_models[name]["cv_accuracy"],
            fitted_models[name]["cv_f1_macro"],
        ),
    )

    # 4. Evaluate all tuned models on the untouched test set for final comparison.
    print("\n=== Untouched Test-Set Evaluation ===")
    test_metrics_by_model: dict[str, dict[str, Any]] = {}
    for name, info in fitted_models.items():
        y_pred = info["pipeline"].predict(X_test_raw)
        metrics = compute_classification_metrics(y_test, y_pred, class_names)
        test_metrics_by_model[name] = metrics

        comparison_rows.append(
            {
                "model_name": name,
                "scaler_type": info["scaler_type"],
                "cv_accuracy": round(info["cv_accuracy"], 6),
                "cv_accuracy_std": round(info["cv_accuracy_std"], 6),
                "cv_f1_macro": round(info["cv_f1_macro"], 6),
                "test_accuracy": round(metrics["accuracy"], 6),
                "test_precision_macro": round(metrics["precision_macro"], 6),
                "test_recall_macro": round(metrics["recall_macro"], 6),
                "test_f1_macro": round(metrics["f1_macro"], 6),
                "test_f1_weighted": round(metrics["f1_weighted"], 6),
                "selected_best": name == best_model_name,
                "best_params": json.dumps(info["best_params"]),
            }
        )

        marker = " [SELECTED]" if name == best_model_name else ""
        print(
            f"  {name:23s} | Test Acc={metrics['accuracy']:.4f} | "
            f"Prec={metrics['precision_macro']:.4f} | Rec={metrics['recall_macro']:.4f} | "
            f"F1={metrics['f1_macro']:.4f}{marker}"
        )

    comparison_rows.sort(
        key=lambda row: (row["cv_accuracy"], row["test_accuracy"]),
        reverse=True,
    )

    # 5. Save best trained model & required preprocessing objects inside models/
    best_info = fitted_models[best_model_name]
    best_pipeline = best_info["pipeline"]
    best_test_metrics = test_metrics_by_model[best_model_name]

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    best_model_file = models_path / "best_crop_model.joblib"
    joblib.dump(best_pipeline, best_model_file)

    preprocessor_file = save_preprocessor_bundle(
        feature_pipeline=best_pipeline.named_steps["preprocess"],
        label_encoder=label_encoder,
        output_path=models_path / "preprocessor.joblib",
    )

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": f"{cv_splits}-fold Stratified CV Accuracy on training split",
        "scaler_type": best_info["scaler_type"],
        "best_params": best_info["best_params"],
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": int(len(X_train_raw)),
        "test_samples": int(len(X_test_raw)),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "class_names": class_names,
        "cv_metrics": {
            "cv_accuracy": best_info["cv_accuracy"],
            "cv_accuracy_std": best_info["cv_accuracy_std"],
            "cv_f1_macro": best_info["cv_f1_macro"],
        },
        "test_metrics": {
            "accuracy": best_test_metrics["accuracy"],
            "precision_macro": best_test_metrics["precision_macro"],
            "recall_macro": best_test_metrics["recall_macro"],
            "f1_macro": best_test_metrics["f1_macro"],
            "f1_weighted": best_test_metrics["f1_weighted"],
        },
    }
    metadata_file = models_path / "model_metadata.json"
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 6. Save evaluation tables, report, confusion matrix & feature importance plots
    tree_fallback = (
        ("Random Forest", fitted_models["Random Forest"]["pipeline"])
        if "Random Forest" in fitted_models
        else None
    )
    eval_artifacts = save_evaluation_artifacts(
        comparison_rows=comparison_rows,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        best_metrics=best_test_metrics,
        class_names=class_names,
        evaluation_dir=evaluation_dir,
        tree_fallback_pipeline=tree_fallback,
    )

    print(f"\nBest Model Selected: {best_model_name}")
    print(f"Saved model        : {best_model_file}")
    print(f"Saved preprocessor : {preprocessor_file}")
    print(f"Saved metadata     : {metadata_file}")
    for key, artifact_path in eval_artifacts.items():
        print(f"Saved {key:24s}: {artifact_path}")

    return {
        "best_model_name": best_model_name,
        "best_model_file": best_model_file,
        "preprocessor_file": preprocessor_file,
        "metadata_file": metadata_file,
        "eval_artifacts": eval_artifacts,
        "comparison_rows": comparison_rows,
        "best_test_metrics": best_test_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train, tune, compare, and evaluate Crop Recommendation ML models."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    args = parser.parse_args()

    train_and_select_models(
        csv_path=args.csv,
        models_dir=args.models_dir,
        evaluation_dir=args.evaluation_dir,
    )


if __name__ == "__main__":
    main()
