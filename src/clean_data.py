
import pandas as pd
from pathlib import Path

# Load original dataset
df = pd.read_csv("dataset/customer_churn.csv")

print("===== DATA CLEANING STARTED =====")

# 1. Remove unnecessary spaces from string columns
string_columns = df.select_dtypes(
    include=["str", "object"]
).columns

for column in string_columns:
    df[column] = df[column].str.strip()

# 2. Convert TotalCharges into numerical format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 3. Check missing values after conversion
print("\n===== MISSING VALUES AFTER CONVERSION =====")
print(df.isnull().sum())

# 4. Display rows containing missing values
print("\n===== INVALID TOTAL CHARGES RECORDS =====")
print(df[df["TotalCharges"].isnull()])

# 5. Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"]).copy()

# 6. Remove customerID because it is an identifier,
# not a useful predictive feature
df = df.drop(columns=["customerID"])

# 7. Verify cleaned dataset
print("\n===== CLEANED DATASET =====")
print("Shape:", df.shape)

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== FINAL MISSING VALUES =====")
print(df.isnull().sum())

# 8. Save cleaned dataset
Path("dataset").mkdir(exist_ok=True)

df.to_csv(
    "dataset/cleaned_customer_churn.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
