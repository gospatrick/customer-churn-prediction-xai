
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_customer_churn.csv")

# Create reports directory
Path("reports").mkdir(exist_ok=True)

# Set visualization style
sns.set_theme(style="whitegrid")

# Convert churn into numerical values for analysis
df["ChurnBinary"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("===== EXPLORATORY DATA ANALYSIS =====")

# 1. Overall churn distribution
print("\nChurn distribution:")
print(df["Churn"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("reports/churn_distribution.png")
plt.close()

# 2. Churn by contract type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Customer Churn by Contract Type")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/churn_by_contract.png")
plt.close()

# 3. Tenure distribution by churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Churn")
plt.tight_layout()
plt.savefig("reports/tenure_vs_churn.png")
plt.close()

# 4. Monthly charges by churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.tight_layout()
plt.savefig("reports/monthly_charges_vs_churn.png")
plt.close()

# 5. Churn rate by payment method
payment_churn = (
    df.groupby("PaymentMethod")["ChurnBinary"]
    .mean()
    .sort_values(ascending=False) * 100
)

print("\nChurn rate by payment method:")
print(payment_churn.round(2))

plt.figure(figsize=(10, 5))
sns.barplot(x=payment_churn.index, y=payment_churn.values)
plt.title("Churn Rate by Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("reports/churn_by_payment.png")
plt.close()

# 6. Churn rate by technical support
support_churn = (
    df.groupby("TechSupport")["ChurnBinary"]
    .mean() * 100
)

print("\nChurn rate by technical support:")
print(support_churn.round(2))

plt.figure(figsize=(8, 5))
sns.barplot(x=support_churn.index, y=support_churn.values)
plt.title("Churn Rate by Technical Support")
plt.ylabel("Churn Rate (%)")
plt.tight_layout()
plt.savefig("reports/churn_by_support.png")
plt.close()

# 7. Correlation of numerical features
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(8, 6))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")
plt.close()

print("\nAll visualizations saved in reports/")

