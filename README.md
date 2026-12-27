# Customer Churn Prediction with Explainable AI

A machine learning project that predicts customer churn using the IBM
Telco Customer Churn dataset. It includes data preparation, exploratory
analysis, model training and optimization, SHAP-based explainability, a
FastAPI prediction service, and an interactive Streamlit dashboard.

## Project Overview

Customer churn occurs when customers stop using a company's services.
Identifying customers who may leave can help businesses understand churn
patterns and make better-informed retention decisions.

This project builds a binary classification pipeline to estimate whether
a customer is likely to churn. It also uses Explainable AI (XAI) to show
which customer attributes have the greatest influence on model
predictions.

### Main objectives

-   Prepare and explore customer churn data.
-   Train and compare multiple classification models.
-   Optimize the classification threshold with a focus on identifying
    churners.
-   Explain model behaviour using SHAP.
-   Serve predictions through a REST API.
-   Provide an interactive dashboard for customer-level predictions.

## Features

-   Data cleaning and preprocessing
-   Exploratory data analysis (EDA) and visual reports
-   Logistic Regression, Random Forest, and XGBoost model training
-   Model comparison and threshold optimization
-   SHAP feature-importance analysis
-   FastAPI backend with prediction and health endpoints
-   Streamlit dashboard for entering customer details and viewing
    predictions

## Technology Stack

  Area                Tools
  ------------------- -----------------------
  Language            Python
  Data handling       pandas, NumPy
  Machine learning    scikit-learn, XGBoost
  Explainability      SHAP
  Visualization       Matplotlib, Seaborn
  API                 FastAPI, Uvicorn
  Dashboard           Streamlit
  Model persistence   joblib
  Version control     Git, GitHub

## Dataset

The project uses the **IBM Telco Customer Churn** dataset, commonly
distributed through Kaggle.

The original dataset contains 7,043 customer records and 21 columns,
including customer account information, subscribed services, billing
details, and the churn target.

During preprocessing: - `customerID` is removed because it is an
identifier rather than a predictive customer feature. - `TotalCharges`
is converted to a numeric field. - 11 records with blank or invalid
`TotalCharges` values are removed. - The resulting cleaned dataset
contains **7,032 records and 20 columns**. - The data is split into
training and testing sets using an 80/20 stratified split with
`random_state=42`.

The prepared feature set contains 19 input features: 4 numeric and 15
categorical.

> Dataset note: Check the dataset's original source and license before
> redistributing the raw CSV in another project or repository.

## Project Structure

``` text
customer-churn-prediction/
├── api/
│   ├── __init__.py
│   └── main.py
├── app/
│   └── dashboard.py
├── dataset/
│   ├── customer_churn.csv
│   ├── cleaned_customer_churn.csv
│   └── splits/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_test.csv
│       └── feature_info.json
├── models/
│   ├── best_model.joblib
│   ├── logistic_regression_pipeline.joblib
│   ├── random_forest_pipeline.joblib
│   ├── xgboost_pipeline.joblib
│   └── model_config.json
├── notebooks/
├── reports/
│   ├── model_comparison.csv
│   ├── shap_feature_importance.csv
│   ├── shap_feature_importance.png
│   ├── shap_summary.png
│   └── [EDA and model evaluation plots]
├── src/
│   ├── analyze_data.py
│   ├── clean_data.py
│   ├── explain_model.py
│   ├── explore_data.py
│   ├── optimize_model.py
│   ├── prepare_data.py
│   └── train_models.py
├── .gitignore
└── requirements.txt
```

## Machine Learning Workflow

1.  **Data exploration:** Inspect the dataset, feature types, missing
    values, and churn distribution.
2.  **Data cleaning:** Convert `TotalCharges`, handle invalid values,
    and remove the customer identifier.
3.  **Feature preparation:** Separate the target from the 19 input
    features and create a stratified train/test split.
4.  **Model training:** Train Logistic Regression, Random Forest, and
    XGBoost pipelines.
5.  **Model evaluation:** Compare classification metrics and ROC-AUC.
6.  **Threshold optimization:** Select a decision threshold that
    prioritizes identifying churners.
7.  **Explainability:** Use SHAP to examine the influence of transformed
    features.
8.  **Deployment:** Load the selected model in FastAPI and connect the
    Streamlit dashboard to the API.

## Model Results

The initial model comparison selected Logistic Regression as the
strongest baseline by F1-score.

  Model                   Accuracy   Precision   Recall   F1-score   ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ---------
  Logistic Regression       80.38%      64.85%   57.22%     60.80%    83.59%
  Random Forest             78.89%      62.38%   51.87%     56.64%    81.94%
  XGBoost                   78.61%      61.37%   52.67%     56.69%    83.11%

### Optimized Logistic Regression

The decision threshold was tuned to improve recall for the churn class.
The selected threshold was approximately **0.1433**.

  Metric        Test result
  ----------- -------------
  Accuracy           64.32%
  Precision          42.14%
  Recall             91.71%
  F1-score           57.74%
  F2-score           74.24%
  ROC-AUC            83.59%

**Interpretation:** The optimized threshold identifies a larger
proportion of actual churners, with 91.71% recall. This comes with lower
precision (42.14%) and accuracy (64.32%), meaning more customers who do
not churn may also be flagged. The threshold should therefore be
selected according to the business cost of missed churners versus
unnecessary retention outreach.

Metrics are from the project's recorded evaluation output. Results may
vary if the data split, preprocessing, package versions, or model
configuration changes.

## Explainable AI with SHAP

SHAP (SHapley Additive exPlanations) is used to interpret the trained
model and estimate how features contribute to its predictions.

The highest mean absolute SHAP values in the recorded analysis included:

1.  `tenure`
2.  `TotalCharges`
3.  `MonthlyCharges`
4.  `Contract_Month-to-month`
5.  `InternetService_Fiber optic`
6.  `Contract_Two year`

These results indicate that customer tenure, charges, contract type, and
internet service are influential features in the model. SHAP importance
describes model behaviour; it does not establish that a feature causes
churn.

Generated explainability outputs: - `reports/shap_summary.png` -
`reports/shap_feature_importance.png` -
`reports/shap_feature_importance.csv`

## API

The FastAPI application loads the saved model and model configuration.

### Start the API

Activate the virtual environment, then run from the project root:

``` powershell
python -m uvicorn api.main:app --reload
```

The API runs locally at:

``` text
http://127.0.0.1:8000
```

Interactive API documentation:

``` text
http://127.0.0.1:8000/docs
```

Available endpoints:

  Method   Endpoint     Purpose
  -------- ------------ ---------------------------------------------
  GET      `/`          API root/status information
  GET      `/health`    Health and model-loading status
  POST     `/predict`   Predict churn for supplied customer details

Use the Swagger documentation at `/docs` to inspect the request schema
and test predictions.

## Streamlit Dashboard

Keep the FastAPI server running. Open a second terminal, activate the
same virtual environment, and run:

``` powershell
streamlit run app/dashboard.py
```

The dashboard is available locally at:

``` text
http://localhost:8501
```

Enter the customer information in the dashboard and submit the form. The
dashboard sends the input to the FastAPI `/predict` endpoint and
displays the prediction returned by the API.

## Installation and Setup

### 1. Clone the repository

``` bash
git clone https://github.com/gospatrick/customer-churn-prediction-xai.git
cd customer-churn-prediction-xai
```

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the Python executable inside the
virtual environment directly or follow your system's virtual-environment
activation guidance.

### 3. Install dependencies

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the API

``` powershell
python -m uvicorn api.main:app --reload
```

### 5. Start the dashboard

In a second terminal, navigate to the project directory, activate the
virtual environment, and run:

``` powershell
streamlit run app/dashboard.py
```

**Important:** Start the API before using the dashboard, because the
dashboard sends requests to the local API at `http://127.0.0.1:8000`.

## Reproducing the Training Workflow

The following scripts are available in `src/`:

``` powershell
python src/explore_data.py
python src/clean_data.py
python src/prepare_data.py
python src/analyze_data.py
python src/train_models.py
python src/optimize_model.py
python src/explain_model.py
```

Run the scripts from the project root. The model and report outputs are
saved under `models/` and `reports/`. Re-running the workflow may
overwrite generated artifacts. The API and dashboard use the saved model
and configuration files.

## Limitations and Future Improvements

-   The dataset is a historical sample and may not represent every
    telecom business or current customer population.
-   The selected threshold favours recall and produces a relatively high
    number of false positives.
-   Model performance should be monitored and re-evaluated on newer data
    before real-world use.
-   SHAP explanations describe the trained model's behaviour and should
    not be interpreted as causal conclusions.
-   Future work could include cross-validation, probability calibration,
    cost-sensitive evaluation, automated tests, model monitoring, and
    deployment to a hosted environment.

## Author

**Gos Patrick Arockia Raj**

GitHub: [@gospatrick](https://github.com/gospatrick)

## Disclaimer

This project is developed for learning and demonstration purposes.
Predictions should not be used as the sole basis for real customer
decisions without further validation, fairness assessment, privacy
review, and business evaluation.
