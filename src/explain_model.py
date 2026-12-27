
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
TEST_PATH = BASE_DIR / "dataset" / "splits" / "X_test.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. LOAD MODEL AND TEST DATA
# --------------------------------------------------

print("\n===== LOADING MODEL =====")

model = joblib.load(MODEL_PATH)
X_test = pd.read_csv(TEST_PATH)

print("Model loaded successfully.")
print("Test dataset shape:", X_test.shape)

# --------------------------------------------------
# 3. TRANSFORM DATA
# --------------------------------------------------

print("\n===== PREPARING SHAP DATA =====")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Use a sample to keep SHAP computation manageable.
X_background = X_test.sample(
    n=min(100, len(X_test)),
    random_state=42
)

X_explain = X_test.sample(
    n=min(300, len(X_test)),
    random_state=42
)

background_transformed = preprocessor.transform(X_background)
explain_transformed = preprocessor.transform(X_explain)

feature_names = preprocessor.get_feature_names_out()

print("Transformed feature count:", len(feature_names))

# --------------------------------------------------
# 4. CREATE SHAP EXPLAINER
# --------------------------------------------------

print("\n===== CALCULATING SHAP VALUES =====")

explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

shap_values = explainer.shap_values(
    explain_transformed
)

# Handle possible output formats.
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, -1]

print("SHAP values calculated successfully.")

# --------------------------------------------------
# 5. SHAP SUMMARY PLOT
# --------------------------------------------------

print("\n===== GENERATING SUMMARY PLOT =====")

plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    explain_transformed,
    feature_names=feature_names,
    show=False,
    max_display=20
)

plt.title("SHAP Summary - Customer Churn Prediction")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 6. SHAP FEATURE IMPORTANCE PLOT
# --------------------------------------------------

print("\n===== GENERATING FEATURE IMPORTANCE =====")

plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    explain_transformed,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    max_display=20
)

plt.title("SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. DISPLAY TOP FEATURES
# --------------------------------------------------

importance = abs(shap_values).mean(axis=0)

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": importance
})

feature_importance = feature_importance.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

print("\n===== TOP 15 IMPORTANT FEATURES =====")
print(feature_importance.head(15).to_string(index=False))

feature_importance.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\n===== SHAP ANALYSIS COMPLETED =====")
print("Saved: reports/shap_summary.png")
print("Saved: reports/shap_feature_importance.png")
print("Saved: reports/shap_feature_importance.csv")

