
import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"

# --------------------------------------------------
# 2. LOAD MODEL AND THRESHOLD
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

THRESHOLD = config["threshold"]

# --------------------------------------------------
# 3. CREATE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using Machine Learning and Explainable AI.",
    version="1.0.0"
)

# --------------------------------------------------
# 4. CUSTOMER INPUT SCHEMA
# --------------------------------------------------

class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

# --------------------------------------------------
# 5. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running",
        "version": "1.0.0",
        "documentation": "/docs"
    }

# --------------------------------------------------
# 6. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "threshold": THRESHOLD
    }

# --------------------------------------------------
# 7. CUSTOMER CHURN PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame(
        [customer.model_dump()]
    )

    # Predict churn probability
    probability = float(
        model.predict_proba(customer_data)[0][1]
    )

    # Apply optimized threshold
    prediction = int(probability >= THRESHOLD)

    if prediction == 1:
        result = "Customer likely to churn"
    else:
        result = "Customer unlikely to churn"

    return {
        "prediction": prediction,
        "result": result,
        "churn_probability": round(probability, 4),
        "threshold": round(THRESHOLD, 4)
    }
