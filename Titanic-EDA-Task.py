import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load Dataset
df = pd.read_csv("titanic.csv")

# 1. Basic Information
print("===== DATASET INFORMATION =====")
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# 2. Handle Missing Values
if "Age" in df.columns:
    df["Age"] = df["Age"].fillna(df["Age"].median())

if "Embarked" in df.columns:
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 3. Summary Statistics
print("\n===== SUMMARY STATISTICS =====")
print(df.describe(include="all"))

# 4. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# 5. Survival by Gender
plt.figure(figsize=(8, 5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

# 6. Fare by Passenger Class
plt.figure(figsize=(8, 5))
sns.boxplot(x="Pclass", y="Fare", data=df)
plt.title("Fare by Passenger Class")
plt.show()

# 7. Correlation Heatmap
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()

# 8. Survival Percentage by Class
print("\n===== SURVIVAL BY PASSENGER CLASS =====")

survival_class = pd.crosstab(
    df["Pclass"],
    df["Survived"],
    normalize="index"
) * 100

print(survival_class)

# 9. Outlier Detection
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers")
plt.show()

z_scores = np.abs(stats.zscore(df["Fare"]))
outliers = df[z_scores > 3]

print("\nNumber of Fare Outliers:", len(outliers))

# 10. Pair Plot
sns.pairplot(
    df[["Age", "Fare", "Parch", "Survived"]],
    hue="Survived"
)

plt.show()

# 11. Insights
print("\n===== KEY INSIGHTS =====")

female_survival = (
    df[df["Sex"] == "female"]["Survived"].mean() * 100
)

male_survival = (
    df[df["Sex"] == "male"]["Survived"].mean() * 100
)

print(f"Female Survival Rate: {female_survival:.2f}%")
print(f"Male Survival Rate: {male_survival:.2f}%")

print("\nPassengers in higher classes had better survival chances.")
print("Female passengers survived more often than male passengers.")
print("Fare shows a relationship with survival.")

print("\nEDA Project Completed Successfully!")
