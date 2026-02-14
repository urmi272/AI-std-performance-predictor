from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import joblib

df = pd.read_csv("data/processed/clean_data.csv")
X = df.drop("G3", axis=1)
y = df["G3"]

X = pd.get_dummies(X)

model = joblib.load("models/model.pkl")
pred = model.predict(X)

print(confusion_matrix(y, pred))
print(classification_report(y, pred))
