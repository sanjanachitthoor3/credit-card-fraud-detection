# 💳 Credit Card Fraud Detection using Machine Learning

An end-to-end machine learning pipeline for detecting fraudulent credit card transactions using **XGBoost**, **Isolation Forest**, and **Streamlit**.

---

## 📌 Overview

This project implements a fraud detection system that combines supervised learning with anomaly detection to identify suspicious credit card transactions while handling severe class imbalance.

The application allows users to enter transaction details and instantly predict whether the transaction is fraudulent.

---

## 📸 Application Preview

### 🏠 Home Screen

![Home](screenshots/home.png)

---

### 🚨 Fraud Prediction

![Fraud Prediction](screenshots/fraud.png)

---

### ✅ Legitimate Transaction Prediction

![Legitimate Prediction](screenshots/legit.png)

---

## ✨ Features

- End-to-end fraud detection pipeline
- Feature engineering
- Isolation Forest anomaly detection
- Logistic Regression baseline
- XGBoost classifier
- Class imbalance handling
- Streamlit web application
- Real-time fraud prediction with probability scores

---

## 📊 Dataset

The project uses a credit card transaction dataset containing approximately **1 million transactions**.

### Input Features

- Distance from Home
- Distance from Last Transaction
- Ratio to Median Purchase Price
- Used Chip
- Used PIN Number
- Online Order

### Target

- **0** → Legitimate Transaction
- **1** → Fraudulent Transaction

---

## 🏗️ ML Pipeline

```text
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Standard Scaling
      │
      ▼
Isolation Forest
      │
      ▼
Anomaly Score
      │
      ▼
XGBoost Classifier
      │
      ▼
Fraud Prediction
```

---

## ⚙️ Feature Engineering

Additional features created during preprocessing:

- High Purchase Flag
- Suspicious Distance Jump
- Distance Ratio Interaction
- Chip × Online Interaction
- Isolation Forest Anomaly Score

---

## 🤖 Models Used

| Model               | Purpose                |
| ------------------- | ---------------------- |
| Logistic Regression | Baseline model         |
| Isolation Forest    | Anomaly detection      |
| XGBoost             | Final fraud classifier |

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

---

## 📈 Evaluation Metrics

- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

---

## 🚀 Run Locally

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-fraud-detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 📂 Project Structure

```text
credit-card-fraud-detection/
│
├── app.py
├── model_train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
├── models/
└── screenshots/
```

---

## 🔮 Future Improvements

- SHAP Explainability
- Hyperparameter Tuning
- Threshold Optimization
- Precision–Recall Curve
- Streamlit Cloud Deployment

---

## 👩‍💻 Author

**Sanjana Chitthoor**

B.Tech Computer Science Engineering

SRM University AP
