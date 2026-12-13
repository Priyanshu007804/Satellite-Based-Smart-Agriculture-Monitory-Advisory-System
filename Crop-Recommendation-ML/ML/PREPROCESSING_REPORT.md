# Dataset Preprocessing Report — Crop Recommendation ML

## 1. Source & Schema Verification
- **Dataset:** `Crop-Recommendation-ML/Dataset/Crop_recommendation.csv` (unmodified)
- **Shape:** `2,200` rows × `8` columns
- **Input Features (`7`):** `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`
- **Target Variable (`1`):** `label` (`22` unique crop classes)
- **Missing Values:** `0` across all 8 columns
- **Exact Duplicate Rows:** `0`

### Verified Data Types
| Column | Role | Dtype |
| :--- | :--- | :--- |
| `N` | Feature | `int64` |
| `P` | Feature | `int64` |
| `K` | Feature | `int64` |
| `temperature` | Feature | `float64` |
| `humidity` | Feature | `float64` |
| `ph` | Feature | `float64` |
| `rainfall` | Feature | `float64` |
| `label` | Target | `str` |

---

## 2. Feature Distributions

| Feature | Min | P25 | Median | P75 | Max | Mean | Std | Skew |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `N` | `0.000` | `21.000` | `37.000` | `84.250` | `140.000` | `50.552` | `36.917` | `0.510` |
| `P` | `5.000` | `28.000` | `51.000` | `68.000` | `145.000` | `53.363` | `32.986` | `1.011` |
| `K` | `5.000` | `20.000` | `32.000` | `49.000` | `205.000` | `48.149` | `50.648` | `2.375` |
| `temperature` | `8.826` | `22.769` | `25.599` | `28.562` | `43.675` | `25.616` | `5.064` | `0.185` |
| `humidity` | `14.258` | `60.262` | `80.473` | `89.949` | `99.982` | `71.482` | `22.264` | `-1.092` |
| `ph` | `3.505` | `5.972` | `6.425` | `6.924` | `9.935` | `6.470` | `0.774` | `0.284` |
| `rainfall` | `20.211` | `64.552` | `94.868` | `124.267` | `298.560` | `103.464` | `54.958` | `0.966` |

---

## 3. Outlier & Domain Plausibility Analysis

Univariate `1.5 × IQR` fences were computed diagnostically alongside physical agricultural domain bounds (`N`: 0–300, `P`: 0–300, `K`: 0–400, `temperature`: -10–60 °C, `humidity`: 0–100 %, `ph`: 0–14, `rainfall`: 0–1000 mm):

| Feature | IQR Fence `[Low, High]` | IQR Outliers | Share | Domain Violations | Crops Contributing to IQR Tails |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `N` | `[-73.88, 179.12]` | `0` | `0.00%` | `0` | — |
| `P` | `[-32.00, 128.00]` | `138` | `6.27%` | `0` | `apple` (`70`), `grapes` (`68`) |
| `K` | `[-23.50, 92.50]` | `200` | `9.09%` | `0` | `grapes` (`100`), `apple` (`100`) |
| `temperature` | `[14.08, 37.25]` | `86` | `3.91%` | `0` | `papaya` (`35`), `grapes` (`34`), `orange` (`17`) |
| `humidity` | `[15.73, 134.48]` | `30` | `1.36%` | `0` | `chickpea` (`30`) |
| `ph` | `[4.54, 8.35]` | `57` | `2.59%` | `0` | `mothbeans` (`42`), `chickpea` (`13`), `mango` (`2`) |
| `rainfall` | `[-25.02, 213.84]` | `100` | `4.55%` | `0` | `rice` (`68`), `papaya` (`17`), `coconut` (`15`) |

**Key Decision — Retain All Observations:**  
Every observation passes agricultural plausibility bounds (`0` domain violations). The global IQR tail values correspond directly to legitimate crop biology (for instance, `grapes` and `apple` account for all `200` high-`K` rows; `rice`, `papaya`, and `coconut` account for all `100` high-`rainfall` rows). Blindly removing IQR outliers would erase entire crop classes (`grapes` and `apple`) and distort monsoon crop distributions.

---

## 4. Class Distribution
- **Total Classes:** `22`
- **Samples per Class:** Exactly `100` rows per class across all 22 crops (`rice`, `maize`, `chickpea`, `kidneybeans`, `pigeonpeas`, `mothbeans`, `mungbean`, `blackgram`, `lentil`, `pomegranate`, `banana`, `mango`, `grapes`, `watermelon`, `muskmelon`, `apple`, `orange`, `papaya`, `coconut`, `cotton`, `jute`, `coffee`).
- The dataset is **perfectly balanced**, requiring no oversampling or class weighting.

---

## 5. Leakage-Free Reusable Pipeline Design (`ML/preprocessing.py`)

Implemented in `Crop-Recommendation-ML/ML/preprocessing.py`:

1. **Split Before Fit (Leakage Prevention):**  
   `split_dataset()` performs an 80/20 **stratified** `train_test_split` (`random_state=42`) yielding `1,760` training rows (`80` per class) and `440` test rows (`20` per class) *before* any statistics are computed.
2. **Scikit-learn `Pipeline` (`build_feature_pipeline`):**  
   - Step 1: `SimpleImputer(strategy="median")` — guards future live IoT/weather inference against occasional missing sensor values, using training medians only.
   - Step 2: Configurable scaler (`"standard"` using `StandardScaler`, `"robust"` using `RobustScaler` for skewed/tail features like `K`, or `"none"` for scale-invariant tree ensembles).
3. **Target Encoding (`LabelEncoder`):**  
   Fitted exclusively on `y_train_labels` and applied to `y_test_labels`.
4. **Inference & Serialization Reuse:**  
   - `format_inference_features()` and `preprocess_inference_inputs()` enforce exact `FEATURE_COLUMNS` ordering and transform dict/sequence/DataFrame payloads cleanly using the fitted pipeline.
   - `save_preprocessor_bundle()` and `load_preprocessor_bundle()` persist and reload `{feature_pipeline, label_encoder, feature_names, target_column}` via `joblib`.

### Execution Verification Summary
- `prepare_datasets(scaler_type="standard")`:
  - `X_train`: `(1760, 7)`, `y_train`: `(1760,)` (`80` samples/class)
  - `X_test`: `(440, 7)`, `y_test`: `(440,)` (`20` samples/class)
  - Scaled `X_train` means `≈ 0.0` and stds `= 1.0` across all 7 features
  - Single-sample inference check transformed `(1, 7)` cleanly
- Verified `scaler_type="robust"` and `scaler_type="none"` also return `(1760, 7)` / `(440, 7)`.
