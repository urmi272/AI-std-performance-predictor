from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/model.pkl")
features = joblib.load("models/features.pkl")

@app.route("/", methods=["GET", "POST"])
def predict():
    result = None
    score = None

    if request.method == "POST":
        data = request.form.to_dict()

        # Create input schema
        input_df = pd.DataFrame(0, index=[0], columns=features)

        numeric_map = {
            "studytime": float(data.get("studytime", 0)),
            "absences": float(data.get("absences", 0)),
            "health": float(data.get("health", 0)),
            "failures": float(data.get("failures", 0)),
            "G1": float(data.get("G1", 0)),
            "G2": float(data.get("G2", 0)),
        }

        for k, v in numeric_map.items():
            if k in input_df.columns:
                input_df[k] = v

        pred = model.predict(input_df)
        score = round(float(pred[0]), 2)

        # Category mapping
        if score <= 9:
            result = "At Risk 🚨"
        elif score <= 14:
            result = "Average ⚖️"
        else:
            result = "Good 🌟"

    return render_template("index.html", result=result, score=score)

if __name__ == "__main__":
    app.run(debug=True)
