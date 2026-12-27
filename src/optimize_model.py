
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "dataset" / "splits"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\n===== LOADING DATA =====")

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")
y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze()

# --------------------------------------------------
# 3. IDENTIFY FEATURE TYPES
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# --------------------------------------------------
# 5. VALIDATION SPLIT
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# --------------------------------------------------
# 6. COMPARE MODELS AND TUNE THRESHOLDS
# --------------------------------------------------

configurations = {
    "Standard Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),
    "Balanced Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
}

results = []
best_f2 = -1
best_model_name = None
best_threshold = 0.5

print("\n===== VALIDATION RESULTS =====")

for name, classifier in configurations.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_fit, y_fit)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_val, probabilities
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f2_scores = (
        5 * precision * recall /
        (4 * precision + recall + 1e-10)
    )

    best_index = np.argmax(f2_scores)
    threshold = float(thresholds[best_index])
    validation_f2 = float(f2_scores[best_index])

    print(f"\n{name}")
    print(f"Best threshold: {threshold:.4f}")
    print(f"Validation F2: {validation_f2:.4f}")
    print(f"Validation precision: {precision[best_index]:.4f}")
    print(f"Validation recall: {recall[best_index]:.4f}")

    results.append({
        "model": name,
        "threshold": threshold,
        "validation_f2": validation_f2,
        "validation_precision": float(precision[best_index]),
        "validation_recall": float(recall[best_index])
    })

    if validation_f2 > best_f2:
        best_f2 = validation_f2
        best_model_name = name
        best_threshold = threshold

# --------------------------------------------------
# 7. TRAIN SELECTED MODEL ON FULL TRAINING DATA
# --------------------------------------------------

print("\n===== SELECTED MODEL =====")
print(best_model_name)
print("Selected threshold:", round(best_threshold, 4))

final_classifier = configurations[best_model_name]

best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", final_classifier)
])

best_pipeline.fit(X_train, y_train)

# --------------------------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------------------------

test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(
    y_test, test_predictions, zero_division=0
)
recall = recall_score(
    y_test, test_predictions, zero_division=0
)
f1 = f1_score(y_test, test_predictions, zero_division=0)
f2 = fbeta_score(
    y_test, test_predictions, beta=2, zero_division=0
)
roc_auc = roc_auc_score(y_test, test_probabilities)

print("\n===== FINAL TEST RESULTS =====")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"F2 Score : {f2:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, test_predictions)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title("Optimized Model - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "optimized_confusion_matrix.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 10. SAVE MODEL AND CONFIGURATION
# --------------------------------------------------

joblib.dump(
    best_pipeline,
    MODEL_DIR / "best_model.joblib"
)

configuration = {
    "selected_model": best_model_name,
    "threshold": best_threshold,
    "validation_f2": best_f2,
    "test_metrics": {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "roc_auc": roc_auc
    },
    "validation_comparison": results
}

with open(MODEL_DIR / "model_config.json", "w") as file:
    json.dump(configuration, file, indent=4)

print("\n===== OPTIMIZATION COMPLETED =====")
print("Model saved: models/best_model.joblib")
print("Configuration saved: models/model_config.json")
print("Confusion matrix saved: reports/optimized_confusion_matrix.png")

