📊 Customer Satisfaction Prediction System (Full-Stack ML Project)
📌 Project Overview

Customer satisfaction is a critical indicator of service quality and business success.
This project implements an end-to-end machine learning solution to predict Customer Satisfaction Rating using historical customer support and purchase-related data.

The system analyzes customer demographics, ticket details, response timelines, and resolution behavior to classify satisfaction levels and deliver real-time predictions through a full-stack web application.

This project demonstrates industry-level ML workflow, including preprocessing, EDA, feature engineering, model comparison, ensemble learning, API deployment, and frontend integration.

🚀 Key Highlights

End-to-end Machine Learning lifecycle

Multiple ML models with hyperparameter tuning

Class imbalance handling using SMOTE

Stacking ensemble for improved performance

Flask REST API for real-time predictions

ReactJS frontend with dynamic form and result visualization

Production-ready model serialization and deployment

📂 Dataset Description

Source: Kaggle – Customer Support Ticket Dataset

File: customer_support_tickets.csv

Key Features

Ticket metadata (type, priority, channel, status)

Customer details (age, gender)

Purchase and response timestamps

Resolution timelines

Target Variable: Customer Satisfaction Rating (Multi-class)

🧹 Data Preprocessing

Missing value analysis using missingno

Median imputation for satisfaction rating

Placeholder handling for missing resolution data

Datetime parsing and cleanup

Removal of irrelevant identifiers and free-text columns

🛠 Feature Engineering

Extraction of:

Year, Month, Day, Hour from datetime fields

Encoding of categorical variables using Label Encoding

Feature normalization using StandardScaler

📊 Exploratory Data Analysis (EDA)

Feature distribution using histograms

Outlier detection using boxplots

Correlation analysis using heatmaps

Target class distribution visualization

Identification and handling of class imbalance

⚖️ Train–Test Split & Imbalance Handling

80:20 stratified train-test split

SMOTE (Synthetic Minority Oversampling Technique) applied on training data

Ensured balanced class representation

🤖 Machine Learning Models Implemented
Model	Purpose
Logistic Regression	Baseline classifier
Decision Tree	Non-linear pattern learning
Support Vector Classifier (SVC)	Margin-based classification
XGBoost	Gradient boosting for complex patterns
Random Forest	Robust ensemble learning
Stacking Classifier	Final ensemble model

All models were optimized using RandomizedSearchCV.

📈 Model Evaluation Metrics

Each model was evaluated using:

Accuracy Score

Precision, Recall, F1-Score

Confusion Matrix

A comparative analysis was performed to identify the best-performing model.

🧠 Final Model Artifacts

Saved using joblib:

prediction.pkl – Trained ML model

scaler.pkl – Feature scaler

label_encoder.pkl – Categorical encoder

🏗 System Architecture

User
 ↓
ReactJS Frontend
 ↓
Flask REST API
 ↓
Machine Learning Model
 ↓
Predicted Satisfaction Output


This modular three-tier architecture ensures scalability and real-world deployment readiness.

🔧 Backend – Flask API
Responsibilities

Accept JSON input

Validate and preprocess data

Encode categorical variables

Apply scaling

Generate predictions

Return JSON response

API Endpoint
POST /predict

🎨 Frontend – ReactJS
Features

Interactive customer ticket form

Client-side validation

API communication using Fetch

Loading and error handling

Human-readable satisfaction result display

Satisfaction Levels Displayed

Very Dissatisfied

Dissatisfied

Neutral

Satisfied

Very Satisfied

🧪 Testing

Tested using unseen data

Verified with classification metrics

Cross-validation applied for robustness

🛠 Technology Stack

Frontend

ReactJS

HTML, CSS, JavaScript

Backend

Flask (REST API)

Flask-CORS

Machine Learning

Scikit-learn

XGBoost

Imbalanced-learn (SMOTE)

Data Processing & Visualization

Pandas, NumPy

Matplotlib, Seaborn

missingno

Model Storage

Joblib


🔮 Future Enhancements

Real-time cloud deployment

Dashboard integration

Explainable AI (SHAP / LIME)

Continuous model retraining

Authentication and user management

✅ Conclusion

This project delivers a complete full-stack machine learning application for customer satisfaction prediction.
It reflects real-world ML engineering practices, suitable for internship evaluation, portfolio presentation, and production-grade systems.

👤 Author

Ashutosh Pandey
Machine Learning & Full-Stack Developer