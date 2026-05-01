# Credit Card Fraud Detection System

An end-to-end Machine Learning project that detects fraudulent credit card transactions using imbalanced classification techniques, synthetic transaction simulation, real-time prediction APIs, and interactive analytics.

## Overview

Credit card fraud causes significant financial losses for banks, payment gateways, merchants, and customers. Detecting fraudulent transactions in real time is a critical challenge due to:

* Highly imbalanced datasets
* Evolving fraud patterns
* Need for low-latency predictions
* High cost of false negatives

This project builds a production-inspired fraud detection pipeline using Machine Learning, FastAPI, and modern software engineering practices.

## Features

* Synthetic fraud transaction generation
* Data preprocessing and feature engineering
* Class imbalance handling using SMOTE
* Random Forest fraud detection model
* Precision, Recall, ROC-AUC evaluation
* Confusion matrix visualization
* Batch prediction support
* FastAPI REST API for real-time scoring
* Exportable prediction reports
* GitHub-ready modular code structure

## Project Architecture

```text
Transaction Data
      ↓
Data Preprocessing
      ↓
SMOTE Oversampling
      ↓
Random Forest Model
      ↓
Fraud Prediction
      ↓
Risk Score + Alert
      ↓
API / Dashboard
```

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn
* Matplotlib
* Seaborn
* FastAPI
* Uvicorn
* Joblib

## Folder Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── experimentation.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── models/
│   └── fraud_detector.pkl
│
├── outputs/
│   ├── reports/
│   └── predictions/
│
├── images/
├── app/
│   └── api.py
│
├── requirements.txt
├── README.md
└── main.py
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection

python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Dataset

This project uses synthetically generated credit card transaction data that closely simulates real-world fraud patterns while preserving privacy and ensuring reproducibility.

Place your dataset here:

```text
data/raw/creditcard.csv
```

## Running the Project

```bash
python main.py
```

## Starting the API

```bash
uvicorn app.api:app --reload
```

API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Model Performance

Typical performance on synthetic data:

* Precision: 0.95+
* Recall: 0.92+
* ROC-AUC: 0.99+

> Actual results may vary depending on the dataset and random seed.

## Generated Outputs

* Trained Model: `models/fraud_detector.pkl`
* Confusion Matrix: `outputs/reports/confusion_matrix.png`
* Prediction Report: `outputs/predictions/sample_predictions.csv`

## API Example

### Request

```json
{
  "Time": 12345,
  "Amount": 2500.50,
  "V1": 0.25,
  "V2": -1.42,
  "V3": 0.67
}
```

### Response

```json
{
  "fraud_prediction": 1,
  "fraud_probability": 0.9876
}
```

## Key Machine Learning Concepts

* Imbalanced Classification
* Oversampling with SMOTE
* Random Forest Classification
* Precision-Recall Tradeoff
* Fraud Risk Scoring
* Model Serialization
* REST API Deployment

## Future Improvements

* XGBoost / LightGBM Integration
* Real-Time Kafka Streaming
* SHAP Explainability
* Docker Deployment
* CI/CD Pipeline
* Next.js Analytics Dashboard
* Cloud Deployment on AWS/GCP/Azure

## Learning Outcomes

This project demonstrates:

* Data Cleaning
* Feature Engineering
* Imbalanced Learning
* Model Evaluation
* API Development
* Project Structuring
* GitHub Portfolio Buildin
## Author

Rohit Kumar
