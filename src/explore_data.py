
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/customer_churn.csv")

# 1. Dataset dimensions
print("\n===== DATASET SHAPE =====")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. First five records
print("\n===== FIRST FIVE RECORDS =====")
print(df.head())

# 3. Column information
print("\n===== DATASET INFORMATION =====")
df.info()

# 4. Missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 5. Duplicate records
print("\n===== DUPLICATE RECORDS =====")
print("Duplicates:", df.duplicated().sum())

# 6. Target distribution
print("\n===== CHURN DISTRIBUTION =====")
print(df["Churn"].value_counts())

print("\n===== CHURN PERCENTAGE =====")
print(df["Churn"].value_counts(normalize=True) * 100)

# 7. Statistical summary
print("\n===== NUMERICAL SUMMARY =====")
print(df.describe())

# 8. Categorical columns
print("\n===== CATEGORICAL COLUMNS =====")
print(df.select_dtypes(include="object").columns.tolist())
