import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load clean data
df = pd.read_csv("data/processed/clean_data.csv")

# Split features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# Save feature schema
feature_columns = X.columns
joblib.dump(feature_columns, "models/features.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train regression model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, pred)

# Save model
joblib.dump(model, "models/model.pkl")

print("RMSE:", rmse)
print("R2 Score:", r2)
