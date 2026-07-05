"""
AI Student Performance Predictor - Flask app.

Fixes from the original version:
  - render_template() now actually has a templates/ folder to find (the app
    used to crash on the first request).
  - Inference uses the same sklearn Pipeline saved by model_training.py,
    so there's no manual column-matching / dummy-variable logic that can
    drift out of sync with training.
  - Real input validation with helpful error messages instead of silently
    coercing bad input to 0.

Two model variants are exposed:
  - "full"  : includes G1/G2 (prior grades) - most accurate, but only
              useful once the school year is mostly over.
  - "early" : excludes G1/G2 - usable as a genuine early-warning tool,
              at the cost of much lower accuracy (this tradeoff is shown
              directly in the UI so it isn't hidden from the user).
"""
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify

from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, LEAKAGE_FEATURES, FORM_SECTIONS

app = Flask(__name__)

MODELS = {}
METRICS = {}

for variant in ("full", "early"):
    MODELS[variant] = joblib.load(f"models/model_{variant}.pkl")
    with open(f"models/metrics_{variant}.json") as f:
        METRICS[variant] = json.load(f)


def categorize(score):
    if score <= 9:
        return {"label": "At Risk", "emoji": "\U0001F6A8", "level": "risk"}
    elif score <= 14:
        return {"label": "Average", "emoji": "\u2696\uFE0F", "level": "average"}
    else:
        return {"label": "Good", "emoji": "\U0001F31F", "level": "good"}


def build_input_frame(payload, variant):
    """Validate incoming form/JSON data and build a one-row DataFrame
    with exactly the columns the given model variant was trained on."""
    numeric_cols = [c for c in NUMERIC_FEATURES if not (variant == "early" and c in LEAKAGE_FEATURES)]
    categorical_cols = list(CATEGORICAL_FEATURES.keys())

    errors = []
    row = {}

    for col in numeric_cols:
        spec = NUMERIC_FEATURES[col]
        raw = payload.get(col)
        if raw is None or str(raw).strip() == "":
            errors.append(f"'{spec['label']}' is required.")
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"'{spec['label']}' must be a number.")
            continue
        if val < spec["min"] or val > spec["max"]:
            errors.append(f"'{spec['label']}' must be between {spec['min']} and {spec['max']}.")
            continue
        row[col] = val

    for col in categorical_cols:
        spec = CATEGORICAL_FEATURES[col]
        raw = payload.get(col)
        if raw not in spec["options"]:
            errors.append(f"'{spec['label']}' must be one of {spec['options']}.")
            continue
        row[col] = raw

    if errors:
        return None, errors

    return pd.DataFrame([row]), None


def predict_with_interval(variant, X):
    """Point prediction plus a rough uncertainty band. For tree-ensemble
    models we use the spread across individual trees; otherwise we fall
    back to the model's overall test RMSE as a +/- band."""
    pipe = MODELS[variant]
    pred = float(pipe.predict(X)[0])
    pred = float(np.clip(pred, 0, 20))

    model = pipe.named_steps["model"]
    if hasattr(model, "estimators_") and hasattr(model.estimators_[0], "predict"):
        preprocessed = pipe.named_steps["preprocess"].transform(X)
        try:
            tree_preds = np.array([est.predict(preprocessed)[0] for est in model.estimators_])
            std = float(tree_preds.std())
        except Exception:
            std = METRICS[variant]["test_metrics"]["rmse"]
    else:
        std = METRICS[variant]["test_metrics"]["rmse"]

    low = float(np.clip(pred - std, 0, 20))
    high = float(np.clip(pred + std, 0, 20))
    return round(pred, 2), round(low, 2), round(high, 2)


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        leakage_features=LEAKAGE_FEATURES,
        metrics=METRICS,
        form_sections=FORM_SECTIONS,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or request.form.to_dict()
    variant = payload.get("variant", "full")
    if variant not in MODELS:
        return jsonify({"errors": [f"Unknown model variant '{variant}'."]}), 400

    X, errors = build_input_frame(payload, variant)
    if errors:
        return jsonify({"errors": errors}), 400

    score, low, high = predict_with_interval(variant, X)
    category = categorize(score)

    top_features = METRICS[variant]["feature_importance"][:6]

    return jsonify({
        "variant": variant,
        "score": score,
        "range": {"low": low, "high": high},
        "category": category,
        "model_type": METRICS[variant]["model_type"],
        "model_r2": round(METRICS[variant]["test_metrics"]["r2"], 3),
        "model_rmse": round(METRICS[variant]["test_metrics"]["rmse"], 3),
        "top_features": top_features,
    })


if __name__ == "__main__":
    app.run(debug=True)
