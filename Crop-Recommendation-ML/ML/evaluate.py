"""Evaluation utilities and visualization helpers for Crop Recommendation ML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.preprocessing import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    load_dataset,
    load_preprocessor_bundle,
    split_dataset,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "evaluation"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Calculate standard multi-class evaluation metrics, confusion matrix, and report."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: Sequence[str],
    model_name: str,
    output_path: str | Path,
) -> Path:
    """Save an annotated confusion matrix heatmap image."""
    cm_arr = np.asarray(cm)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    threshold = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = int(cm_arr[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > threshold else "black",
                )

    ax.set_title(f"Confusion Matrix — {model_name} (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Crop", fontsize=11)
    ax.set_ylabel("Actual Crop", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_importance(
    pipeline: Any,
    feature_names: Sequence[str],
    model_name: str,
    output_path: str | Path,
) -> Path | None:
    """Plot feature importances if the underlying classifier exposes feature_importances_."""
    classifier = (
        pipeline.named_steps["classifier"]
        if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps
        else pipeline
    )
    if not hasattr(classifier, "feature_importances_"):
        return None

    importances = np.asarray(classifier.feature_importances_, dtype=float)
    order = np.argsort(importances)
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = importances[order]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(sorted_names, sorted_vals, color="#2B8A3E")
    for bar, val in zip(bars, sorted_vals):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.1f}%",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(sorted_vals) * 1.18 if len(sorted_vals) else 1.0)
    ax.set_title(f"Feature Importance — {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot side-by-side CV and Test accuracy comparison across candidate models."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(comparison_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    cv_bars = ax.bar(
        x - width / 2,
        comparison_df["cv_accuracy"] * 100.0,
        width,
        label="5-Fold Stratified CV Accuracy (%)",
        color="#1C7ED6",
    )
    test_bars = ax.bar(
        x + width / 2,
        comparison_df["test_accuracy"] * 100.0,
        width,
        label="Untouched Test Accuracy (%)",
        color="#2B8A3E",
    )

    for bars in (cv_bars, test_bars):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.35,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    min_acc = float(
        min(comparison_df["cv_accuracy"].min(), comparison_df["test_accuracy"].min()) * 100.0
    )
    ax.set_ylim(max(0.0, min_acc - 5.0), 102.0)
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["model_name"], rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Crop Recommendation Model Comparison", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_evaluation_artifacts(
    comparison_rows: list[dict[str, Any]],
    best_model_name: str,
    best_pipeline: Any,
    best_metrics: dict[str, Any],
    class_names: Sequence[str],
    evaluation_dir: str | Path = DEFAULT_EVALUATION_DIR,
    tree_fallback_pipeline: tuple[str, Any] | None = None,
) -> dict[str, Path]:
    """Persist comparison tables, classification report, confusion matrix, and charts."""
    eval_dir = Path(evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = pd.DataFrame(comparison_rows)
    csv_path = eval_dir / "model_comparison.csv"
    json_path = eval_dir / "model_comparison.json"
    comparison_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")

    comp_chart_path = plot_model_comparison(
        comparison_df, eval_dir / "model_comparison.png"
    )

    report_path = eval_dir / "best_model_classification_report.txt"
    report_path.write_text(
        f"Best Selected Model: {best_model_name}\n"
        f"Test Accuracy: {best_metrics['accuracy']:.6f}\n"
        f"Macro Precision: {best_metrics['precision_macro']:.6f}\n"
        f"Macro Recall: {best_metrics['recall_macro']:.6f}\n"
        f"Macro F1-score: {best_metrics['f1_macro']:.6f}\n\n"
        f"{best_metrics['classification_report_text']}",
        encoding="utf-8",
    )

    best_json_path = eval_dir / "best_model_evaluation.json"
    best_payload = {
        "best_model": best_model_name,
        "accuracy": best_metrics["accuracy"],
        "precision_macro": best_metrics["precision_macro"],
        "recall_macro": best_metrics["recall_macro"],
        "f1_macro": best_metrics["f1_macro"],
        "precision_weighted": best_metrics["precision_weighted"],
        "recall_weighted": best_metrics["recall_weighted"],
        "f1_weighted": best_metrics["f1_weighted"],
        "confusion_matrix": best_metrics["confusion_matrix"],
        "class_names": list(class_names),
        "classification_report": best_metrics["classification_report_dict"],
    }
    best_json_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

    cm_path = plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        class_names=class_names,
        model_name=best_model_name,
        output_path=eval_dir / "confusion_matrix.png",
    )

    saved: dict[str, Path] = {
        "comparison_csv": csv_path,
        "comparison_json": json_path,
        "comparison_chart": comp_chart_path,
        "classification_report": report_path,
        "best_evaluation_json": best_json_path,
        "confusion_matrix_chart": cm_path,
    }

    fi_path = plot_feature_importance(
        best_pipeline,
        feature_names=FEATURE_COLUMNS,
        model_name=best_model_name,
        output_path=eval_dir / "feature_importance.png",
    )
    if fi_path is not None:
        saved["feature_importance_chart"] = fi_path
    elif tree_fallback_pipeline is not None:
        fallback_name, fallback_pipe = tree_fallback_pipeline
        fallback_fi = plot_feature_importance(
            fallback_pipe,
            feature_names=FEATURE_COLUMNS,
            model_name=fallback_name,
            output_path=eval_dir / "feature_importance.png",
        )
        if fallback_fi is not None:
            saved["feature_importance_chart"] = fallback_fi

    return saved


def evaluate_saved_model(
    model_path: str | Path = DEFAULT_MODELS_DIR / "best_crop_model.joblib",
    preprocessor_path: str | Path = DEFAULT_MODELS_DIR / "preprocessor.joblib",
    csv_path: str | Path = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Reload the saved model and preprocessor bundle and evaluate on the untouched test split."""
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Saved model not found: {model_file}")

    pipeline = joblib.load(model_file)
    bundle = load_preprocessor_bundle(preprocessor_path)
    label_encoder = bundle["label_encoder"]

    df = load_dataset(csv_path)
    _, X_test_raw, _, y_test_labels = split_dataset(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )
    y_test = label_encoder.transform(y_test_labels)
    y_pred = pipeline.predict(X_test_raw)

    class_names = [str(c) for c in label_encoder.classes_]
    return compute_classification_metrics(y_test, y_pred, class_names)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved Crop Recommendation model on the test split."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODELS_DIR / "best_crop_model.joblib",
    )
    parser.add_argument(
        "--preprocessor",
        type=Path,
        default=DEFAULT_MODELS_DIR / "preprocessor.joblib",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATASET_PATH)
    args = parser.parse_args()

    metrics = evaluate_saved_model(
        model_path=args.model,
        preprocessor_path=args.preprocessor,
        csv_path=args.csv,
    )
    print("=== Saved Model Test Evaluation ===")
    print(f"Accuracy           : {metrics['accuracy']:.4f}")
    print(f"Precision (macro)  : {metrics['precision_macro']:.4f}")
    print(f"Recall (macro)     : {metrics['recall_macro']:.4f}")
    print(f"F1-score (macro)   : {metrics['f1_macro']:.4f}")
    print(f"F1-score (weighted): {metrics['f1_weighted']:.4f}")
    print("\n--- Classification Report ---")
    print(metrics["classification_report_text"])


if __name__ == "__main__":
    main()
