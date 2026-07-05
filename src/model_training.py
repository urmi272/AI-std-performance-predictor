"""
Model training.

Improvements over the original version:
  1. Preprocessing (scaling + one-hot encoding) lives INSIDE an
     sklearn Pipeline with the model, so app.py never has to
     reconstruct feature columns by hand -> no more train/serve skew.
  2. Multiple candidate models are compared with 5-fold cross-validation
     instead of picking RandomForest by default.
  3. The best candidate is hyperparameter-tuned with RandomizedSearchCV.
  4. Two model variants are trained:
       - "full"  : uses all features including G1/G2 (most accurate)
       - "early" : drops G1/G2 (no data leakage from mid-year grades,
                   usable as an actual early-warning tool)
  5. Metrics + feature importance are saved to disk as JSON so the
     web app can display real numbers instead of hard-coded claims.
"""
import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET, LEAKAGE_FEATURES
from data_preprocessing import load_data, clean_data, build_preprocessor

RANDOM_STATE = 42


def get_candidate_models():
    return {
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def compare_models(X, y, preprocessor, cv_folds=5):
    """5-fold CV comparison of candidate models, scored on RMSE."""
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in get_candidate_models().items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        rmse_scores = -scores
        results[name] = {"rmse_mean": float(rmse_scores.mean()), "rmse_std": float(rmse_scores.std())}
        print(f"  {name:<18} CV RMSE: {rmse_scores.mean():.3f} (+/- {rmse_scores.std():.3f})")
    best_name = min(results, key=lambda k: results[k]["rmse_mean"])
    return best_name, results


def tune_model(best_name, X_train, y_train, preprocessor):
    """Randomized hyperparameter search around the best candidate model."""
    param_distributions = {
        "RandomForest": {
            "model__n_estimators": [200, 300, 400, 500],
            "model__max_depth": [None, 5, 8, 12, 16],
            "model__min_samples_split": [2, 4, 6, 8],
            "model__min_samples_leaf": [1, 2, 3, 4],
            "model__max_features": ["sqrt", "log2", None],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4, 5],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        "Ridge": {
            "model__alpha": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
        },
    }

    base_model = get_candidate_models()[best_name]
    pipe = Pipeline([("preprocess", preprocessor), ("model", base_model)])

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_distributions[best_name],
        n_iter=25,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def compute_feature_importance(pipe, X_test, y_test, top_n=10):
    """Model-agnostic permutation importance, mapped back to original column names."""
    result = permutation_importance(
        pipe, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1
    )
    importances = sorted(
        zip(X_test.columns, result.importances_mean),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    return [{"feature": f, "importance": float(round(v, 4))} for f, v in importances]


def train_variant(df, feature_set_name, drop_cols, numeric_cols, categorical_cols):
    print(f"\n=== Training '{feature_set_name}' variant (excluding {drop_cols or 'nothing'}) ===")
    X = df.drop(columns=[TARGET] + drop_cols)
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols)

    print("Comparing candidate models (5-fold CV)...")
    best_name, cv_results = compare_models(X_train, y_train, preprocessor)
    print(f"Best candidate: {best_name}. Tuning hyperparameters...")

    best_pipe, best_params = tune_model(best_name, X_train, y_train, preprocessor)

    metrics = evaluate(best_pipe, X_test, y_test)
    print(f"Test set -> RMSE: {metrics['rmse']:.3f}  MAE: {metrics['mae']:.3f}  R2: {metrics['r2']:.3f}")

    importance = compute_feature_importance(best_pipe, X_test, y_test)

    joblib.dump(best_pipe, f"models/model_{feature_set_name}.pkl")

    meta = {
        "feature_set": feature_set_name,
        "model_type": best_name,
        "best_params": {k.replace("model__", ""): v for k, v in best_params.items()},
        "cv_comparison": cv_results,
        "test_metrics": metrics,
        "feature_importance": importance,
        "features": list(X.columns),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(f"models/metrics_{feature_set_name}.json", "w") as f:
        json.dump(meta, f, indent=2)

    return meta


def main():
    df = load_data("data/raw/student_data.csv")
    df = clean_data(df)
    df.to_csv("data/processed/clean_data.csv", index=False)

    all_numeric = list(NUMERIC_FEATURES.keys())
    all_categorical = list(CATEGORICAL_FEATURES.keys())

    # Full model: every feature, including G1/G2
    full_meta = train_variant(
        df, "full", drop_cols=[],
        numeric_cols=all_numeric, categorical_cols=all_categorical,
    )

    # Early-warning model: no G1/G2 (no mid-year grade leakage)
    early_numeric = [c for c in all_numeric if c not in LEAKAGE_FEATURES]
    early_meta = train_variant(
        df, "early", drop_cols=LEAKAGE_FEATURES,
        numeric_cols=early_numeric, categorical_cols=all_categorical,
    )

    print("\n=== Summary ===")
    print(f"Full model   (with G1/G2):    R2 = {full_meta['test_metrics']['r2']:.3f}, RMSE = {full_meta['test_metrics']['rmse']:.3f}")
    print(f"Early model  (without G1/G2): R2 = {early_meta['test_metrics']['r2']:.3f}, RMSE = {early_meta['test_metrics']['rmse']:.3f}")
    print("\nNote: the gap between these two shows how much of the 'full' model's accuracy")
    print("is really just G1/G2 (prior grades) doing the work, not the other features.")


if __name__ == "__main__":
    main()
