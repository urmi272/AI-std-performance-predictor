from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load("models/model.pkl")

@app.route("/", methods=["GET", "POST"])
def predict():
    result = None
    if request.method == "POST":
        data = request.form.to_dict()
        df = pd.DataFrame([data])
        df = df.astype(float)
        pred = model.predict(df)
        result = pred[0]
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
