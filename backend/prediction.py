import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
import missingno as msno
import joblib

df = pd.read_csv('customer_support_tickets.csv')

print(df.head())

print(df.info())

print(df.isnull().sum())

# Fill missing rating with median
df['Customer Satisfaction Rating'].fillna(df['Customer Satisfaction Rating'].median(), inplace=True)

# Fill missing 'Resolution' with placeholder
df['Resolution'].fillna('No Resolution', inplace=True)

# Verify
print(df['Resolution'].isnull().sum())  # should be 0

df['First Response Time'] = pd.to_datetime(df['First Response Time'], errors='coerce')
df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'], errors='coerce')

df['First Response Time'].fillna(pd.Timestamp('2023-01-01'), inplace=True)
df['Time to Resolution'].fillna(pd.Timestamp('2023-01-01'), inplace=True)

df['First Response Time'].fillna(df['First Response Time'].median(), inplace=True)
df['Time to Resolution'].fillna(df['Time to Resolution'].median(), inplace=True)


# -----------------------------
# 1️⃣ Convert string columns to datetime
# -----------------------------
df['Date of Purchase'] = pd.to_datetime(df['Date of Purchase'], format='%d-%m-%Y', errors='coerce')
df['First Response Time'] = pd.to_datetime(df['First Response Time'], format='%d-%m-%Y %H:%M', errors='coerce')
df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'], format='%d-%m-%Y %H:%M', errors='coerce')

# -----------------------------
# 2️⃣ Extract meaningful features instead of durations
# -----------------------------
# From First Response Time
df['Response_Year'] = df['First Response Time'].dt.year
df['Response_Month'] = df['First Response Time'].dt.month
df['Response_Day'] = df['First Response Time'].dt.day
df['Response_Hour'] = df['First Response Time'].dt.hour

# From Time to Resolution
df['Resolution_Year'] = df['Time to Resolution'].dt.year
df['Resolution_Month'] = df['Time to Resolution'].dt.month
df['Resolution_Day'] = df['Time to Resolution'].dt.day
df['Resolution_Hour'] = df['Time to Resolution'].dt.hour


df['Purchase_Year'] = df['Date of Purchase'].dt.year
df['Purchase_Month'] = df['Date of Purchase'].dt.month
df['Purchase_Day'] = df['Date of Purchase'].dt.day



# Drop unnecessary columns
df.drop([
    'Ticket ID', 'Customer Name', 'Customer Email',
    'Ticket Subject', 'Ticket Description',
    'Resolution', 'Date of Purchase',
    'First Response Time', 'Time to Resolution'
], axis=1, inplace=True, errors='ignore')

from sklearn.preprocessing import LabelEncoder

# Make a copy of dataframe
df_encoded = df.copy()

# Identify categorical columns
cat_cols = df_encoded.select_dtypes(include=['object']).columns

# Initialize label encoder
le = LabelEncoder()

# Apply encoding to each categorical column
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])


import seaborn as sns
target = 'Customer Satisfaction Rating'

plt.figure(figsize=(7, 4))
sns.countplot(x=target, data=df, palette='Set2')
plt.title("Class Distribution - Customer Satisfaction Rating")
plt.xlabel("Satisfaction Class")
plt.ylabel("Count")
plt.show()

# ------------------------------
# Split features and target
# ------------------------------
X = df_encoded.drop('Customer Satisfaction Rating', axis=1)
y = df_encoded['Customer Satisfaction Rating']


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply SMOTE (before scaling)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

# ======================================
# Logistic Regression
# ======================================
print("\n🔹 Training Logistic Regression...")
log_reg = LogisticRegression(max_iter=1000)
param_dist = {
    "C": [0.1, 1, 10, 50, 100],
    "solver": ['liblinear', 'lbfgs']
}
random_lr = RandomizedSearchCV(log_reg,  param_distributions= param_dist, cv=5, n_jobs=-1, scoring='accuracy')
random_lr.fit(X_train_scaled, y_train_res)

y_pred_lr = random_lr.predict(X_test_scaled)
print(f"Best Params (Logistic Regression): {random_lr.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")


# ======================================
# Decision Tree Classifier
# ======================================
print("\n🔹 Training Decision Tree Classifier...")
dt = DecisionTreeClassifier(random_state=42)
param_dist_dt = {
    "max_depth": [3, 5, 7, 10, 15, None],
    "min_samples_split": [2, 5, 10, 15],
    "criterion": ['gini', 'entropy']
}
rand_dt = RandomizedSearchCV(dt, param_distributions=param_dist_dt, 
                             n_iter=10, cv=5, n_jobs=-1, scoring='accuracy', random_state=42)
rand_dt.fit(X_train_res, y_train_res)  # no need to scale for tree models

y_pred_dt = rand_dt.predict(X_test_scaled)
print(f"Best Params (Decision Tree): {rand_dt.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}")

# # ======================================
# # Fast Support Vector Classifier (SVC)
# # ======================================
# from sklearn.svm import SVC

# print("\n🔹 Training SVC (Optimized)...")

# # ✅ Use a smaller subset for hyperparameter tuning (speeds up search)
# X_sample = X_train_scaled[:int(0.5 * len(X_train_scaled))]  # use 40% of data
# y_sample = y_train_res[:int(0.5 * len(y_train_res))]

# # Base model
# svc = SVC(probability=False)

# # Simplified parameter grid for faster search
# param_dist_svc = {
#     "C": [0.1, 1, 10],
#     "kernel": ['linear', 'rbf'],
#     "gamma": ['scale']  # removed 'auto' to reduce grid size
# }

# # Randomized search with fewer iterations & folds
# rand_svc = RandomizedSearchCV(
#     svc,
#     param_distributions=param_dist_svc,
#     n_iter=4,           # reduced from 10
#     cv=3,               # reduced from 5
#     n_jobs=-1,
#     scoring='accuracy',
#     random_state=42
# )

# # Train on smaller subset
# rand_svc.fit(X_sample, y_sample)

# # Predict on full test set
# y_pred_svc = rand_svc.predict(X_test_scaled)

# # Evaluation
# print(f"\n✅ Best Params (SVC): {rand_svc.best_params_}")
# print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred_svc):.4f}")



# # ======================================
# # XGBoost Classifier (with label fix)
# # ======================================
# from xgboost import XGBClassifier
# from sklearn.model_selection import RandomizedSearchCV
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# print("\n🔹 Training XGBoost Classifier...")

# # ✅ Adjust labels to start from 0 (required by XGBoost)
# y_train_res_xgb = y_train_res - 1
# y_test_xgb = y_test - 1

# # Initialize model
# xgb = XGBClassifier(eval_metric='mlogloss', use_label_encoder=False, random_state=42)

# # Parameter distribution for RandomizedSearchCV
# param_dist_xgb = {
#     "n_estimators": [50, 100, 200, 300],
#     "learning_rate": [0.01, 0.05, 0.1, 0.2],
#     "max_depth": [3, 5, 7, 9],
#     "subsample": [0.6, 0.8, 1.0],
#     "colsample_bytree": [0.6, 0.8, 1.0]
# }

# # Randomized search setup
# rand_xgb = RandomizedSearchCV(
#     xgb,
#     param_distributions=param_dist_xgb,
#     n_iter=10,
#     cv=5,
#     n_jobs=-1,
#     scoring='accuracy',
#     random_state=42
# )

# # Fit model
# rand_xgb.fit(X_train_scaled, y_train_res_xgb)

# # Predict on test set
# y_pred_xgb = rand_xgb.predict(X_test_scaled)

# # Convert predictions back to original labels (1–5 instead of 0–4)
# y_pred_xgb = y_pred_xgb + 1

# # Evaluation
# print(f"\n✅ Best Params (XGBoost): {rand_xgb.best_params_}")
# print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")


# # ------------------------------
# # Random Forest Classifier
# # ------------------------------
# rf = RandomForestClassifier(random_state=42)
# param_dist = {
#     'n_estimators': [100, 150, 200, 250, 300, 350, 400],         # random integers between 100–400
#     'max_depth': [5, 10, 15, 20, None],
#     'min_samples_split': [2,4,6,8,10]        # random integers between 2–10
# }

# random_search = RandomizedSearchCV(
#     estimator=rf,
#     param_distributions=param_dist,
#     n_iter=10,                 # number of random combinations to try
#     cv=5,
#     scoring='accuracy',
#     random_state=42,
#     n_jobs=-1
# )
# random_search.fit(X_train_scaled, y_train_res)

# best_model = random_search.best_estimator_
# y_pred_rf = random_search.predict(X_test)
# # ------------------------------
# # Evaluation
# # ------------------------------
# print("🎯 Best Parameters:", random_search.best_params_)
# print("🎯 Accuracy:", accuracy_score(y_test, y_pred_rf))



main_model = rand_dt.best_estimator_  # ✅ Save the trained model, not just params
joblib.dump(main_model, 'prediction.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le, 'label_encoder.pkl')

print("✅ Model and scaler saved successfully!")
