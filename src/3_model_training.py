import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import numpy as np
import pickle
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

# ── Load the cleaned training data ─────────────────────────────────────────────
train = pd.read_csv(os.path.join(OUTPUT_DIR, 'train_clean.csv'))

TARGET = 'trip_distance_miles'

# X = the inputs the model learns from
# y = the answer we want the model to predict
X = train.drop(columns=[TARGET])
y = train[TARGET]

print("Input shape:", X.shape)
print("Sample of y (what we predict):", y.head().values)

# ── Split into training set and validation set ─────────────────────────────────
# We hold back 20% of data to test model accuracy BEFORE submitting
# test_size=0.2 means 80% for training, 20% for checking
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining on {len(X_train)} rows, validating on {len(X_val)} rows")

# ── Helper function: evaluate a trained model ──────────────────────────────────
def evaluate(name, model, X_val, y_val):
    predictions = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae  = mean_absolute_error(y_val, predictions)
    print(f"  {name:25s}  RMSE: {rmse:.4f}  |  MAE: {mae:.4f}")
    return rmse

# ── Model 1: Linear Regression ─────────────────────────────────────────────────
# The simplest ML model — draws the best straight line through the data
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

# ── Model 2: Random Forest ─────────────────────────────────────────────────────
# Builds 200 decision trees and averages their answers — usually much better
model_rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model_rf.fit(X_train, y_train)

# ── Model 3: XGBoost ──────────────────────────────────────────────────────────
# A powerful "boosting" algorithm — often the winner in competitions
model_xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, random_state=42, verbosity=0)
model_xgb.fit(X_train, y_train)

# ── Compare all 3 models ───────────────────────────────────────────────────────
# RMSE = Root Mean Squared Error (lower = better)
# MAE  = Mean Absolute Error     (lower = better)
print("\n--- Model Comparison ---")
rmse_lr  = evaluate("Linear Regression", model_lr,  X_val, y_val)
rmse_rf  = evaluate("Random Forest",     model_rf,  X_val, y_val)
rmse_xgb = evaluate("XGBoost",          model_xgb, X_val, y_val)

# ── Pick the best model and save it ───────────────────────────────────────────
scores = {
    'Linear Regression': (rmse_lr,  model_lr),
    'Random Forest':     (rmse_rf,  model_rf),
    'XGBoost':           (rmse_xgb, model_xgb),
}

best_name  = min(scores, key=lambda k: scores[k][0])
best_model = scores[best_name][1]

print(f"\nBest Model: {best_name}")

# Save the best model to a file so we can load it later
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(os.path.join(OUTPUT_DIR, 'best_model.pkl'), 'wb') as f:
    pickle.dump({'model': best_model, 'features': list(X.columns)}, f)

print("Model saved to outputs/best_model.pkl")
