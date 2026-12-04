"""
Task 6: Rainfall-Runoff Baselines (SCS-CN Method & Random Forest)

IMPORTANT NOTE:
    The target variable ('era5_runoff_proxy_mm') is ERA5-Land modelled runoff,
    which is a PROXY, NOT measured river discharge from a gauge station.

What this script does:
1. Loads daily CHIRPS rainfall and ERA5-Land runoff (proxy) from Task 5.
2. Builds simple lag/rolling rainfall features (to capture soil wetness).
3. Splits the data chronologically:
   - First 80% of days -> Training set
   - Last  20% of days -> Testing set (unseen future days)
4. Model 1 (Physics Baseline): SCS-CN (Curve Number) method.
   - Finds the best Curve Number (CN) on the training set, then tests on the test set.
5. Model 2 (ML Baseline): Random Forest Regressor (scikit-learn).
   - Learns patterns from rainfall, recent 3/7/14-day rain, and month.
6. Reports R2 and RMSE for both models and saves predictions + comparison chart.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error

from config import STUDY_AREA_NAME, OUTPUT_DIR

# --- Editable Settings ---
DAILY_CSV = os.path.join(OUTPUT_DIR, "05_daily_rainfall_runoff.csv")
TRAIN_FRACTION = 0.80  # First 80% train, last 20% test


def scs_cn_runoff(rainfall_mm, cn):
    """
    Compute daily surface runoff (mm) using the SCS Curve Number (SCS-CN) formula:
      S  = (25400 / CN) - 254       (max soil water retention in mm)
      Ia = 0.2 * S                  (initial abstraction before runoff starts)
      Q  = (P - Ia)^2 / (P - Ia + S)  when P > Ia, else 0
    """
    s = (25400.0 / cn) - 254.0
    ia = 0.2 * s
    p = np.asarray(rainfall_mm, dtype=float)
    q = np.where(p > ia, ((p - ia) ** 2) / (p - ia + s), 0.0)
    return q


def main():
    print("=== Task 6: Rainfall-Runoff Baselines (SCS-CN vs Random Forest) ===")
    print("NOTE: Target is ERA5-Land runoff (PROXY), not measured river discharge.\n")

    if not os.path.exists(DAILY_CSV):
        raise FileNotFoundError(f"Missing {DAILY_CSV}. Please run 05_rainfall_runoff.py first.")

    df = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Feature Engineering (Simple & Physically Meaningful) ---
    # Lag features: yesterday's and 2-days-ago rainfall
    df["rain_lag1"] = df["rainfall_mm"].shift(1)
    df["rain_lag2"] = df["rainfall_mm"].shift(2)
    # Rolling sums: how wet the soil already is over the past 3, 7, 14 days
    df["rain_roll3"] = df["rainfall_mm"].rolling(3).sum()
    df["rain_roll7"] = df["rainfall_mm"].rolling(7).sum()
    df["rain_roll14"] = df["rainfall_mm"].rolling(14).sum()
    # Calendar month (1..12) to capture monsoon vs dry season
    df["month"] = df["date"].dt.month

    # Drop the first 13 rows that have NaN from the 14-day rolling window
    df_model = df.dropna().reset_index(drop=True)

    # --- Chronological Train / Test Split (80% / 20%) ---
    split_idx = int(len(df_model) * TRAIN_FRACTION)
    train_df = df_model.iloc[:split_idx].copy()
    test_df = df_model.iloc[split_idx:].copy()

    print(f"Total usable days : {len(df_model)}")
    print(f"Train period      : {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} days)")
    print(f"Test  period      : {test_df['date'].min().date()} to {test_df['date'].max().date()} ({len(test_df)} days)")

    y_train = train_df["era5_runoff_proxy_mm"].values
    y_test = test_df["era5_runoff_proxy_mm"].values

    # =========================================================
    # Baseline 1: SCS-CN (Physical Hydrology Formula)
    # =========================================================
    # Find the Curve Number (50..95) that minimizes RMSE on the training set
    best_cn = 78
    best_train_rmse = float("inf")
    for cn_candidate in range(50, 96):
        pred_train = scs_cn_runoff(train_df["rainfall_mm"].values, cn_candidate)
        rmse = root_mean_squared_error(y_train, pred_train)
        if rmse < best_train_rmse:
            best_train_rmse = rmse
            best_cn = cn_candidate

    scs_test_pred = scs_cn_runoff(test_df["rainfall_mm"].values, best_cn)
    scs_r2 = r2_score(y_test, scs_test_pred)
    scs_rmse = root_mean_squared_error(y_test, scs_test_pred)

    # =========================================================
    # Baseline 2: Random Forest Regressor (Simple ML Baseline)
    # =========================================================
    feature_cols = [
        "rainfall_mm",
        "rain_lag1",
        "rain_lag2",
        "rain_roll3",
        "rain_roll7",
        "rain_roll14",
        "month",
    ]
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_test_pred = rf.predict(X_test)
    rf_r2 = r2_score(y_test, rf_test_pred)
    rf_rmse = root_mean_squared_error(y_test, rf_test_pred)

    print("\n--- Test Set Evaluation (Unseen Future Days) ---")
    print(f"1. SCS-CN (best CN = {best_cn}) -> R2 = {scs_r2:.3f}, RMSE = {scs_rmse:.3f} mm/day")
    print(f"2. Random Forest               -> R2 = {rf_r2:.3f}, RMSE = {rf_rmse:.3f} mm/day")

    # Feature importances from Random Forest
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
    print("\n--- Random Forest Feature Importance ---")
    for feat, imp in importances.sort_values(ascending=False).items():
        print(f"  {feat:12s}: {imp * 100:.1f}%")

    # --- Save Test Predictions CSV ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pred_csv = os.path.join(OUTPUT_DIR, "06_runoff_model_predictions.csv")
    out_df = pd.DataFrame(
        {
            "date": test_df["date"].dt.strftime("%Y-%m-%d"),
            "rainfall_mm": test_df["rainfall_mm"].round(3),
            "era5_runoff_proxy_mm": test_df["era5_runoff_proxy_mm"].round(3),
            "scs_cn_pred_mm": np.round(scs_test_pred, 3),
            "rf_pred_mm": np.round(rf_test_pred, 3),
        }
    )
    out_df.to_csv(pred_csv, index=False)
    print(f"\nSaved predictions CSV : {pred_csv}")

    # --- Plot Comparison Chart ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1.4, 1]})

    ax1.plot(test_df["date"], y_test, color="black", linewidth=2, label="ERA5-Land Runoff PROXY (Target)")
    ax1.plot(
        test_df["date"],
        scs_test_pred,
        color="#E67700",
        linestyle="--",
        linewidth=1.5,
        label=f"SCS-CN (CN={best_cn}) | R2={scs_r2:.2f}, RMSE={scs_rmse:.2f}",
    )
    ax1.plot(
        test_df["date"],
        rf_test_pred,
        color="#1C7ED6",
        linewidth=1.8,
        alpha=0.85,
        label=f"Random Forest | R2={rf_r2:.2f}, RMSE={rf_rmse:.2f}",
    )
    ax1.set_title(
        f"Test-Set Runoff Prediction — {STUDY_AREA_NAME}\n"
        "Note: ERA5-Land runoff is a reanalysis model PROXY, not measured river discharge.",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Runoff (mm / day)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Bottom panel: Random Forest feature importance
    importances.plot(kind="barh", ax=ax2, color="#2B8A3E")
    ax2.set_title("Random Forest Feature Importance (What mattered most?)", fontsize=11)
    ax2.set_xlabel("Importance Score")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "06_runoff_model_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved chart           : {chart_path}")


if __name__ == "__main__":
    main()
