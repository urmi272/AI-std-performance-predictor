"""
Model evaluation.

The original script called classification_report()/confusion_matrix() on
G3, a continuous grade (0-20) -- those are classification metrics and
don't mean anything here. This version reports proper regression
diagnostics: RMSE, MAE, R2, and residual/prediction plots, for both the
"full" and "early" model variants trained by model_training.py.
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config import TARGET, LEAKAGE_FEATURES
from data_preprocessing import load_data, clean_data

RANDOM_STATE = 42


def evaluate_variant(feature_set_name, drop_cols):
    df = clean_data(load_data("data/raw/student_data.csv"))
    X = df.drop(columns=[TARGET] + drop_cols)
    y = df[TARGET]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    pipe = joblib.load(f"models/model_{feature_set_name}.pkl")
    pred = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    print(f"\n=== {feature_set_name.upper()} model ===")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R2:   {r2:.3f}")

    # Predicted vs Actual
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, pred, alpha=0.6, edgecolor="k")
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    axes[0].set_xlabel("Actual G3")
    axes[0].set_ylabel("Predicted G3")
    axes[0].set_title(f"{feature_set_name}: Predicted vs Actual")
    axes[0].legend()

    # Residuals
    residuals = y_test - pred
    axes[1].scatter(pred, residuals, alpha=0.6, edgecolor="k")
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Predicted G3")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title(f"{feature_set_name}: Residual Plot")

    plt.tight_layout()
    plt.savefig(f"static/eval_{feature_set_name}.png", dpi=120)
    plt.close(fig)

    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


def main():
    results = {}
    results["full"] = evaluate_variant("full", drop_cols=[])
    results["early"] = evaluate_variant("early", drop_cols=LEAKAGE_FEATURES)

    with open("models/evaluation_summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nPlots saved to static/eval_full.png and static/eval_early.png")


if __name__ == "__main__":
    main()
