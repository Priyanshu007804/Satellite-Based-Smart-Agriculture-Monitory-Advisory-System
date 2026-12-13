# Crop Recommendation ML Pipeline & Model Evaluation Report

Technical report for the **Crop Recommendation ML Pipeline** (`Crop-Recommendation-ML/ML/`), covering preprocessing, multi-model training and selection, test-set evaluation, inference validation, advisory scaffolding, and known real-world limitations.

---

## 1. ML Pipeline Architecture

The ML module is structured into five focused Python modules under `Crop-Recommendation-ML/ML/`:

```text
Dataset/Crop_recommendation.csv
        │
        ▼
ML/preprocessing.py  ──▶ Validation, IQR diagnostics, stratified 80/20 split, Pipeline, LabelEncoder
        │
        ▼
ML/train.py          ──▶ 5-fold StratifiedKFold + GridSearchCV across 4 classifiers (train split only)
        │
        ├──▶ models/          (best_crop_model.joblib, preprocessor.joblib, model_metadata.json)
        └──▶ ML/evaluate.py   ──▶ evaluation/ (metrics, model comparison, confusion matrix, feature importance)
        │
        ▼
ML/predictor.py      ──▶ CropPredictor (7-feature validation, exact preprocessing, Top-3 recommendations)
        │
        └──▶ ML/advisory.py   ──▶ Separate advisory scaffold (soil_moisture, tds, rainfall, optional satellite context)
```

---

## 2. Dataset Description & Seven Input Features

- **Source File:** `Dataset/Crop_recommendation.csv` (unmodified; Atharva Ingle Crop Recommendation Dataset, Apache License 2.0).
- **Dimensions:** `2,200` rows × `8` columns (`0` missing values, `0` exact duplicates).
- **Seven Input Features (`FEATURE_COLUMNS`):**
  1. `N` (`int64`) — soil nitrogen ratio (`0.000` – `140.000`)
  2. `P` (`int64`) — soil phosphorus ratio (`5.000` – `145.000`)
  3. `K` (`int64`) — soil potassium ratio (`5.000` – `205.000`)
  4. `temperature` (`float64`) — temperature in °C (`8.826` – `43.675`)
  5. `humidity` (`float64`) — relative humidity in `%` (`14.258` – `99.982`)
  6. `ph` (`float64`) — soil pH (`3.505` – `9.935`)
  7. `rainfall` (`float64`) — rainfall in `mm` (`20.211` – `298.560`)
- **Target Variable (`TARGET_COLUMN`):** `label` (`str`), `22` perfectly balanced crop classes (`100` rows each).

---

## 3. Data Validation & Preprocessing (`ML/preprocessing.py`)

- `load_dataset()` and `validate_dataset()` verify non-emptiness, exact presence of all 8 columns, numeric dtypes on `FEATURE_COLUMNS`, and non-empty string labels.
- **Outlier Strategy:** `analyze_outliers_iqr()` diagnoses `1.5 × IQR` tail counts (`P`: `138`, `K`: `200`, `temperature`: `86`, `humidity`: `30`, `ph`: `57`, `rainfall`: `100`) alongside `DOMAIN_BOUNDS`. All `2,200` rows have **`0` domain violations**; biological extremes (e.g., `grapes` and `apple` accounting for all `200` high-`K` rows) are intentionally retained. See `ML/PREPROCESSING_REPORT.md` for the full breakdown.

---

## 4. Leakage-Free Stratified Train/Test Split

- `split_dataset()` performs an 80/20 **stratified** `train_test_split` (`random_state=42`) **before** any imputation, scaling, label encoding, or hyperparameter tuning:
  - **Training Split:** `1,760` samples (`80` per crop across `22` classes)
  - **Untouched Test Split:** `440` samples (`20` per crop across `22` classes)

---

## 5. Scaling & Label Encoding

- `build_feature_pipeline(scaler_type=...)` creates an unfitted Scikit-learn `Pipeline` beginning with `SimpleImputer(strategy="median")` (guarding inference against missing values without leaking test statistics):
  - **`"none"`:** Median imputation only — used for scale-invariant tree models (`Random Forest`, `Decision Tree`).
  - **`"standard"`:** Median imputation + `StandardScaler()` — used for distance/margin models (`KNN`, `SVM`).
  - **`"robust"`:** Also supported via `RobustScaler()`.
- `LabelEncoder` is fitted strictly on `y_train_labels` and applied via `.transform()` on `y_test_labels`.
- During cross-validation (`GridSearchCV`), each candidate estimator is wrapped inside `Pipeline([("preprocess", build_feature_pipeline(...)), ("classifier", estimator)])` so every CV fold fits the imputer and scaler strictly on its training fold.

---

## 6. Four Candidate Algorithms & Hyperparameter Search (`ML/train.py`)

All four algorithms are tuned strictly on the `1,760`-row training split using `GridSearchCV` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}` (`refit="accuracy"`):

| Algorithm | Preprocessing | Hyperparameter Grid Searched |
| :--- | :--- | :--- |
| **Random Forest** (`RandomForestClassifier`) | `none` | `n_estimators`: `[100, 200]`, `max_depth`: `[None, 12, 20]`, `min_samples_split`: `[2, 5]` |
| **Decision Tree** (`DecisionTreeClassifier`) | `none` | `criterion`: `["gini", "entropy"]`, `max_depth`: `[None, 10, 15, 20]`, `min_samples_split`: `[2, 5, 10]` |
| **K-Nearest Neighbors** (`KNeighborsClassifier`) | `standard` | `n_neighbors`: `[3, 5, 7, 9, 11]`, `weights`: `["uniform", "distance"]`, `p`: `[1, 2]` |
| **Support Vector Machine** (`SVC(probability=True)`) | `standard` | `C`: `[0.1, 1.0, 10.0, 50.0]`, `kernel`: `["rbf", "linear"]`, `gamma`: `["scale", "auto"]` |

---

## 7. Model Comparison Results & Random Forest Selection

Model selection uses **5-fold Stratified CV accuracy / macro F1 on the training split only** (`X_test` is never used for selection or tuning):

| Model | Scaler | Best Tuned Parameters | 5-Fold CV Accuracy | CV Macro F1 | Untouched Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | `none` | `n_estimators=200`, `max_depth=None`, `min_samples_split=5` | **`0.9960`** (`±0.0050`) | **`0.9960`** | **`0.9955`** | **`0.9957`** | **`0.9955`** | **`0.9955`** |
| **Support Vector Machine** | `standard` | `C=10.0`, `gamma='scale'`, `kernel='linear'` | `0.9858` (`±0.0018`) | `0.9857` | `0.9886` | `0.9897` | `0.9886` | `0.9886` |
| **Decision Tree** | `none` | `criterion='gini'`, `max_depth=None`, `min_samples_split=5` | `0.9858` (`±0.0067`) | `0.9858` | `0.9795` | `0.9806` | `0.9795` | `0.9794` |
| **K-Nearest Neighbors** | `standard` | `n_neighbors=5`, `weights='distance'`, `p=1` | `0.9756` (`±0.0110`) | `0.9754` | `0.9818` | `0.9823` | `0.9818` | `0.9817` |

**Selection Rationale:** Random Forest achieved the highest 5-fold Stratified CV accuracy (`0.9960`) and CV macro F1 (`0.9960`) on the training split and also led all candidates on the untouched test set (`99.55%`).

---

## 8. Final Test Metrics, Confusion Matrix & Feature Importance (`ML/evaluate.py`)

- **Untouched Test Set (`440` samples, `20` per crop):**
  - **Accuracy:** `0.995455` (`99.55%`, `438 / 440` correct)
  - **Macro Precision:** `0.995671`
  - **Macro Recall:** `0.995455`
  - **Macro F1-score:** `0.995452`
  - **Weighted F1-score:** `0.995452`
- **Confusion Matrix Summary (`evaluation/confusion_matrix.png`):**
  - `20` out of `22` crop classes achieved `1.0000` precision, recall, and F1-score (`20/20` correct).
  - Only `2` misclassifications occurred across the entire 440-sample test set: `1` actual `blackgram` sample predicted as `maize` (`blackgram` recall `0.9500`, `maize` precision `0.9524`), and `1` actual `rice` sample predicted as `jute` (`rice` recall `0.9500`, `jute` precision `0.9524`).
- **Random Forest Feature Importance (`evaluation/feature_importance.png`):**
  - `rainfall` (`22.1%`), `humidity` (`22.0%`), `K` (`17.8%`), `P` (`14.9%`), `N` (`10.7%`), `temperature` (`7.5%`), `ph` (`5.1%`).

> **Important Note on Generalization:** The `99.55%` accuracy reflects held-out performance on Atharva Ingle's benchmark dataset (`440` samples) and must **not** be treated as guaranteed real-world field accuracy across uncalibrated sensors, regional soils, or unseen climatic conditions.

---

## 9. Saved Model Artifacts & Evaluation Outputs

- **`models/`:**
  - `models/best_crop_model.joblib`: Fitted Random Forest `Pipeline` (`preprocess` + `classifier`).
  - `models/preprocessor.joblib`: Saved bundle (`feature_pipeline`, `label_encoder`, `feature_names`, `target_column`).
  - `models/model_metadata.json`: Selection criterion, `best_params`, `random_state=42`, `train_samples=1760`, `test_samples=440`, `class_names`, `cv_metrics`, and `test_metrics`.
- **`evaluation/`:**
  - `model_comparison.csv`, `model_comparison.json`, `model_comparison.png`
  - `best_model_classification_report.txt`, `best_model_evaluation.json`
  - `confusion_matrix.png`, `feature_importance.png`

---

## 10. `CropPredictor` Implementation & Input Validation (`ML/predictor.py`)

- `CropPredictor` loads `best_crop_model.joblib`, `preprocessor.joblib`, and `model_metadata.json`, verifying feature name alignment (`FEATURE_COLUMNS`) and `predict_proba()` support.
- `validate_prediction_input()` strictly enforces:
  - Mapping input containing all 7 required features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) — **`ph` and `rainfall` are mandatory**.
  - Rejects `None`, `bool`, non-numeric types, `NaN`, `±inf`, and values outside `DOMAIN_BOUNDS` (`N`: `0–300`, `P`: `0–300`, `K`: `0–400`, `temperature`: `-10–60`, `humidity`: `0–100`, `ph`: `0–14`, `rainfall`: `0–1000`), raising `CropPredictionInputError` with per-field diagnostic messages.
- Applies exact training preprocessing via `preprocess_inference_inputs(validated, self.feature_pipeline)` and calls `self.classifier.predict_proba(preprocessed_df.to_numpy())`.

---

## 11. Top-3 Crop Recommendation Functionality

- `CropPredictor.predict(..., top_k=3)` sorts `predict_proba()` scores descending across all `22` decoded crop labels (`LabelEncoder.inverse_transform()`) and returns:
  - `recommended_crop`: Rank-1 crop label
  - `confidence`: Rank-1 probability (rounded to 6 decimal places)
  - `top_recommendations`: Ordered list of `CropRecommendation(rank, crop, probability)` for the top `k` crops (default `3`).
- Sample untouched test verifications in `ML/predictor.py` confirmed: `rice` (`0.9850`), `jute` (`0.9768`), and `chickpea` (`0.9900`).

---

## 12. Advisory Integration & Limitations (`ML/advisory.py`)

- `generate_advisory()` is a separate post-prediction component accepting optional `AdvisoryContext` (`soil_moisture`, `tds`, `rainfall_mm`, `sar_water_sq_km`, `s2_mndwi_water_sq_km`, `era5_runoff_proxy_mm`, `context_date`, `ph_source`) and optional caller-supplied `AdvisoryThresholds`.
- **`soil_moisture` and `tds` are NOT ML prediction features**—they are used solely as contextual fields in `AdvisoryContext`.
- **Thresholds Pending Domain Calibration:** By default (`thresholds=None`), no agronomic thresholds are assumed or invented; `AdvisoryReport` returns `status="pending_domain_thresholds"` with validated `observed_context`, `missing_context_inputs`, and explanatory notes.
- **Runoff Proxy Disclaimer:** Any `era5_runoff_proxy_mm` value loaded via `load_latest_geospatial_context()` is explicitly tagged as an ERA5-Land reanalysis model proxy, not measured river discharge.

---

## 13. Known Dataset & Real-World Deployment Limitations

1. **Benchmark vs. Field Distribution Shift:** The `99.55%` test accuracy is measured on a clean, perfectly balanced 2,200-row public dataset (`100` samples/crop) and does not guarantee equivalent accuracy on live field farms.
2. **Mandatory `ph` and `rainfall` Gap:** Neither a pH sensor nor a rain gauge is assumed on the ESP32 node; callers must supply verified `ph` and `rainfall` explicitly until valid sensor/external sources are integrated.
3. **Soil Moisture & TDS Excluded from ML:** Because the training dataset lacks `soil_moisture` and `tds`, those ESP32 readings cannot directly influence crop classification without retraining on a calibrated regional dataset.
4. **Uncalibrated Advisory Thresholds:** Rule evaluations in `ML/advisory.py` remain disabled (`"pending_domain_thresholds"`) until sensor units and crop-specific agronomic thresholds are verified.
