import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/processed/clean_data.csv")

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()

# Distribution of Final Grades
plt.figure(figsize=(6,4))
sns.histplot(data=df, x="G3", kde=True)
plt.title("Final Grade Distribution")
plt.show()
