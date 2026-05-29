import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("../dataset/students.csv")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Info")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistics")
print(df.describe())

# Create images folder if not exists
os.makedirs("../images", exist_ok=True)

# Histogram
plt.figure(figsize=(6,4))
plt.hist(df["math score"])
plt.title("Math Score Distribution")
plt.savefig("../images/math_histogram.png")
plt.close()

# Boxplot
plt.figure(figsize=(6,4))
sns.boxplot(x=df["reading score"])
plt.title("Reading Score Boxplot")
plt.savefig("../images/reading_boxplot.png")
plt.close()

# Correlation Heatmap

numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(8,6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.savefig("../images/correlation_heatmap.png")

plt.close()

# Scatter plot
plt.figure(figsize=(6,4))
sns.scatterplot(
    x=df["math score"],
    y=df["writing score"]
)

plt.title("Math vs Writing")

plt.savefig("../images/scatter_plot.png")

plt.close()

print("\nEDA Completed Successfully")