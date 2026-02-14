import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    # Drop missing values
    df = df.dropna()

    # Separate target
    y = df["G3"]
    X = df.drop("G3", axis=1)

    # One-hot encode categorical features
    X = pd.get_dummies(X)

    # Reattach target
    df_final = pd.concat([X, y], axis=1)

    return df_final

if __name__ == "__main__":
    df = load_data("data/raw/student_data.csv")
    df = preprocess_data(df)
    df.to_csv("data/processed/clean_data.csv", index=False)
