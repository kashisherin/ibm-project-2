"""
Project 2: Employee Salary Prediction System
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("="*60)
print("PROJECT 2: EMPLOYEE SALARY PREDICTION SYSTEM")
print("="*60)

print("\n[1] Loading data...")
df = pd.read_csv('employee_salary.csv')
print(f"Loaded {len(df)} employees")

print("\n[2] Preprocessing data...")
le_edu = LabelEncoder()
le_dept = LabelEncoder()
df['education_encoded'] = le_edu.fit_transform(df['education'])
df['department_encoded'] = le_dept.fit_transform(df['department'])

features = ['years_experience', 'skills_count', 'age', 'education_encoded', 'department_encoded']
X = df[features]
y = df['salary']

print("\n[3] Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n[4] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"Training: {len(X_train)}, Test: {len(X_test)}")

print("\n[5] Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("[6] Training Random Forest...")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\n[7] Results:")
print("-" * 40)
print(f"Linear Regression - R²: {r2_score(y_test, y_pred_lr):.4f}")
print(f"Random Forest - R²: {r2_score(y_test, y_pred_rf):.4f}")
print(f"Random Forest - MAE: ${mean_absolute_error(y_test, y_pred_rf):,.2f}")

print("\n[8] Feature Importance:")
for f, imp in zip(features, rf.feature_importances_):
    print(f"  {f}: {imp:.2%}")

print("\n[9] Sample Prediction (5 yrs exp, 3 skills, Bachelor, IT):")
edu_enc = le_edu.transform(['Bachelor'])[0]
dept_enc = le_dept.transform(['IT'])[0]
sample = scaler.transform([[5, 3, 28, edu_enc, dept_enc]])
pred = rf.predict(sample)[0]
print(f"  Predicted Salary: ${pred:,.2f}")

print("\n" + "="*60)
print("PROJECT 2 COMPLETED!")
print("="*60)
