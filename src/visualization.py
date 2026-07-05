"""
Exploratory data visualization. Saves PNGs to static/ instead of calling
plt.show(), so this can run headlessly (e.g. on a server, in CI) and the
output can be reused as images in the web app / README.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import TARGET


def main():
    df = pd.read_csv("data/processed/clean_data.csv")
    numeric_df = df.select_dtypes(include="number")

    # Correlation heatmap (numeric features only)
    plt.figure(figsize=(12, 10))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=False, center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("static/correlation_heatmap.png", dpi=120)
    plt.close()

    # Distribution of final grades
    plt.figure(figsize=(7, 5))
    sns.histplot(data=df, x=TARGET, kde=True, bins=20)
    plt.title("Final Grade (G3) Distribution")
    plt.xlabel("G3 (0-20)")
    plt.tight_layout()
    plt.savefig("static/grade_distribution.png", dpi=120)
    plt.close()

    # G1/G2 vs G3 relationship (visualizes the leakage discussed in README)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(data=df, x="G1", y=TARGET, ax=axes[0], alpha=0.6)
    axes[0].set_title(f"G1 vs {TARGET} (corr={df['G1'].corr(df[TARGET]):.2f})")
    sns.scatterplot(data=df, x="G2", y=TARGET, ax=axes[1], alpha=0.6)
    axes[1].set_title(f"G2 vs {TARGET} (corr={df['G2'].corr(df[TARGET]):.2f})")
    plt.tight_layout()
    plt.savefig("static/leakage_check.png", dpi=120)
    plt.close()

    print("Saved: static/correlation_heatmap.png, static/grade_distribution.png, static/leakage_check.png")


if __name__ == "__main__":
    main()
