# Credit Card Fraud Detection Using Machine Learning

## Project Overview

Credit card fraud is a major challenge in the financial industry. Fraudulent transactions can cause financial losses for both customers and financial institutions.

This project aims to identify fraudulent credit card transactions using machine learning classification algorithms. It analyzes transaction data, handles class imbalance, compares multiple machine learning models, and provides an interactive Streamlit application for fraud prediction.

## Business Problem

Credit card transactions contain a very small percentage of fraudulent activities compared to legitimate transactions. This class imbalance makes fraud detection challenging.

The objective is to build a machine learning model that can identify suspicious transactions while balancing fraud detection (Recall) and false alarms (Precision).

## Project Objectives

- Analyze credit card transaction data using Exploratory Data Analysis (EDA).
- Identify patterns and relationships between transaction features.
- Handle imbalanced data using SMOTE.
- Build and compare multiple machine learning models.
- Optimize the Random Forest model using GridSearchCV.
- Evaluate model performance using classification metrics.
- Develop an interactive fraud detection application using Streamlit.

## Dataset Description

- **Dataset:** Credit Card Fraud Detection
- **Total original records:** 284,807
- **Records after duplicate removal:** 283,726
- **Features:** 30 input features
- **Target variable:** Class

Target variable:
- `0` – Legitimate Transaction
- `1` – Fraudulent Transaction

The dataset contains anonymized transaction features (`V1` to `V28`), along with `Time` and `Amount`.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Plotly
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Workflow

1. Data Loading and Understanding
2. Data Cleaning and Duplicate Removal
3. Exploratory Data Analysis
4. Feature Selection and Target Separation
5. Train-Test Split using Stratification
6. Feature Scaling using StandardScaler
7. Handling Class Imbalance using SMOTE
8. Model Building and Comparison
9. Hyperparameter Tuning using GridSearchCV
10. Model Evaluation
11. Model Saving using Joblib
12. Streamlit Application Development

## Machine Learning Models

The following classification algorithms were implemented and evaluated:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- Tuned Random Forest Classifier

## Model Performance

The tuned Random Forest model achieved the following results on the held-out test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.93% |
| Precision | 77.32% |
| Recall | 78.95% |
| F1-Score | 78.13% |
| ROC-AUC | 97.36% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,629 | 22 |
| Actual Fraud | 20 | 75 |

### Key Observations

- The model correctly identified 75 fraudulent transactions.
- It missed 20 fraudulent transactions.
- It incorrectly flagged 22 legitimate transactions as fraudulent.
- The model achieved a 78.95% fraud detection Recall.

These results demonstrate the importance of evaluating fraud detection models using Precision, Recall, and F1-score rather than relying only on Accuracy.

## Streamlit Application

An interactive web application was developed to demonstrate the trained fraud detection model.

### Application Features

- Overview dashboard with model performance metrics.
- Individual transaction fraud prediction.
- Batch transaction detection using CSV uploads.
- Model performance visualizations.
- Prediction history and downloadable results.
- Interactive charts using Plotly.

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── tuned_random_forest_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── reports/
│
├── src/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

## Future Enhancements

- Experiment with advanced fraud detection algorithms.
- Improve fraud detection Recall while controlling false positives.
- Add real-time transaction monitoring.
- Integrate explainable AI techniques such as SHAP.
- Deploy the application to a cloud platform.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for credit card fraud detection, covering data preprocessing, exploratory analysis, imbalanced data handling, model development, hyperparameter tuning, evaluation, and interactive deployment.

It highlights how machine learning can support financial institutions in identifying potentially fraudulent transactions and improving transaction monitoring.

---

**Project Domain:** FinTech | Machine Learning | Data Analytics

**Developed using:** Python, SQL-ready data workflows, Scikit-learn, and Streamlit