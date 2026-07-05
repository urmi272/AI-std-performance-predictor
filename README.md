# AI Student Performance Predictor

A machine learning web app that predicts a student's final grade (G3, on a
0-20 scale) from academic, lifestyle, and family/background data, using the
[UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance)
(395 students, 2 Portuguese secondary schools).

Two models are trained and served side by side:

| Variant | Uses G1/G2 (prior grades)? | Test R² | Test RMSE | Use case |
|---|---|---|---|---|
| **Full**  | Yes | ~0.80 | ~2.0 | Most accurate; grading-period check-in |
| **Early** | No  | ~0.30 | ~3.8 | Genuine early-warning tool, before mid-year grades exist |

The gap between these two numbers is the point: most of the "full" model's
apparent accuracy comes from the fact that G1/G2 (first/second period
grades) are extremely correlated with G3 (final grade) — not from the
lifestyle or family features. That's a classic **data leakage** trap for
this dataset, and the app is built to surface it honestly rather than
quote a single flattering R² score. The UI has a toggle so anyone can see
the difference for themselves.

## Tech Stack
Python, Pandas, NumPy, scikit-learn, Flask, HTML/CSS/JS (vanilla)

## What's new since the first version

- **Fixed a crash**: `render_template()` had no `templates/` folder to find.
- **Fixed evaluation**: the old script ran `classification_report` /
  `confusion_matrix` on a continuous target; it now reports RMSE, MAE, R²,
  and residual plots.
- **No more train/serve skew**: preprocessing (scaling + one-hot encoding)
  now lives inside an `sklearn.Pipeline` saved with the model, instead of
  the app manually rebuilding dummy columns from a `.pkl` of column names.
- **Model selection, not a fixed choice**: `model_training.py` compares
  Ridge, RandomForest, and GradientBoosting with 5-fold cross-validation,
  then tunes the winner with `RandomizedSearchCV`.
- **Explainability**: permutation feature importance is computed and saved,
  and shown per-prediction in the UI as "teacher's margin notes."
- **Two honest model variants** (full vs. early-warning) instead of one
  model that quietly depends on data you may not have yet.
- **Real input validation** with field-specific error messages, instead of
  silently coercing bad input to 0.
- **Modern UI**: a full-feature form (all 30 inputs, not just 6), a report
  card–style result panel with a live gauge and stamp, and a JSON API.

## Project Structure

```
├── app.py                      # Flask app (page + /api/predict JSON endpoint)
├── requirements.txt
├── data/
│   ├── raw/student_data.csv    # original UCI dataset
│   └── processed/clean_data.csv
├── models/
│   ├── model_full.pkl          # sklearn Pipeline: preprocessing + tuned model
│   ├── model_early.pkl         # same, trained without G1/G2
│   ├── metrics_full.json       # CV results, test metrics, feature importance
│   ├── metrics_early.json
│   └── evaluation_summary.json
├── src/
│   ├── config.py                # single source of truth for the feature schema
│   ├── data_preprocessing.py    # loading, cleaning, ColumnTransformer builder
│   ├── model_training.py        # CV model comparison + tuning + saving
│   ├── model_evaluation.py      # regression metrics + diagnostic plots
│   └── visualization.py         # EDA plots (correlation heatmap, distributions)
├── static/
│   ├── style.css
│   ├── script.js
│   └── *.png                    # generated plots
└── templates/
    └── index.html
```

## Setup

```bash
pip install -r requirements.txt
```

## Retraining the models

```bash
cd "AI std performance predictor"        # project root
PYTHONPATH=src python3 src/model_training.py     # trains + saves both variants
PYTHONPATH=src python3 src/model_evaluation.py   # regression diagnostics + plots
PYTHONPATH=src python3 src/visualization.py      # EDA plots
```

This regenerates `models/model_full.pkl`, `models/model_early.pkl`, their
metrics JSON files, and the PNGs under `static/`.

## Running the app

```bash
python3 app.py
```

Then open `http://127.0.0.1:5000`. The form is grouped into tabs
(Academics, Lifestyle & Habits, Family & Home, School Info); toggle
"Full record" vs. "Early warning" to switch which trained model is used.

There's also a JSON API for programmatic use:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"variant": "full", "age": 17, "studytime": 2, "failures": 0, "absences": 4,
       "G1": 12, "G2": 13, "Medu": 3, "Fedu": 2, "traveltime": 1, "famrel": 4,
       "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 3,
       "school": "GP", "sex": "F", "address": "U", "famsize": "GT3", "Pstatus": "T",
       "Mjob": "teacher", "Fjob": "other", "reason": "course", "guardian": "mother",
       "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes",
       "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no"}'
```

## Honest limitations

- 395 rows from two schools in one region — this will not generalize to
  other school systems, grading scales, or countries.
- The "early" model's R² (~0.3) reflects how hard it genuinely is to
  predict a final grade from lifestyle/family data alone; treat its output
  as a rough signal, not a diagnosis.
- This is a portfolio/learning project, not a validated educational
  assessment tool.

## Future Scope
- Cloud deployment (Docker + a managed platform)
- A model-comparison dashboard across retraining runs
- SHAP-based per-prediction explanations (currently using permutation
  importance, which is global rather than per-instance)
