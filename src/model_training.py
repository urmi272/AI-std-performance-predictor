import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("data/processed/clean_data.csv")

X = df.drop("G3", axis=1)
y = df["G3"]

X = pd.get_dummies(X)

# SAVE FEATURE NAMES
feature_columns = X.columns
joblib.dump(feature_columns, "models/features.pkl")

df = df.reindex(columns=features, fill_value=0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

joblib.dump(model, "models/model.pkl")
print("Model Accuracy:", acc)
