from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/model.pkl")
features = joblib.load("models/features.pkl")

@app.route("/", methods=["GET", "POST"])
def predict():
    result = None
    if request.method == "POST":
        data = request.form.to_dict()
        df = pd.DataFrame([data])

        # Convert numeric safely
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        # Align features
        df = df.reindex(columns=features, fill_value=0)

        pred = model.predict(df)
        result = int(pred[0])

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
