
import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Load cleaned dataset
df = pd.read_csv("dataset/cleaned_customer_churn.csv")

print("===== FEATURE ENGINEERING =====")

# 2. Separate target and input features
X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# 3. Validate target values
if y.isnull().any():
    raise ValueError("Unexpected values found in Churn column.")

# 4. Identify numerical and categorical features
numerical_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Create output directory
output_dir = Path("dataset/splits")
output_dir.mkdir(parents=True, exist_ok=True)

# 7. Save training and testing datasets
X_train.to_csv(output_dir / "X_train.csv", index=False)
X_test.to_csv(output_dir / "X_test.csv", index=False)

y_train.to_csv(output_dir / "y_train.csv", index=False)
y_test.to_csv(output_dir / "y_test.csv", index=False)

# 8. Save feature information
feature_info = {
    "numerical_features": numerical_features,
    "categorical_features": categorical_features
}

with open(output_dir / "feature_info.json", "w") as file:
    json.dump(feature_info, file, indent=4)

# 9. Display dataset information
print("\n===== DATA SPLIT RESULTS =====")

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).round(4) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).round(4) * 100)

print("\n===== FEATURE PREPARATION COMPLETED =====")
