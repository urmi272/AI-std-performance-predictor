import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    df = df.dropna()
    return df

if __name__ == "__main__":
    df = load_data("data/raw/student_data.csv")
    df = preprocess_data(df)
    df.to_csv("data/processed/clean_data.csv", index=False)
