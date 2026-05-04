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

train = pd.read_csv(os.path.join(OUTPUT_DIR, 'train_clean.csv'))

TARGET = 'trip_distance_miles'

X = train.drop(columns=[TARGET])
y = train[TARGET]

print("Input shape:", X.shape)
print("Sample of y (what we predict):", y.head().values)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining on {len(X_train)} rows, validating on {len(X_val)} rows")

def evaluate(name, model, X_val, y_val):
    predictions = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae  = mean_absolute_error(y_val, predictions)
    print(f"  {name:25s}  RMSE: {rmse:.4f}  |  MAE: {mae:.4f}")
    return rmse

model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

model_rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model_rf.fit(X_train, y_train)

model_xgb = XGBRegressor(n_estimators=500, learning_rate=0.05, random_state=42, verbosity=0)
model_xgb.fit(X_train, y_train)

print("\n--- Model Comparison ---")
rmse_lr  = evaluate("Linear Regression", model_lr,  X_val, y_val)
rmse_rf  = evaluate("Random Forest",     model_rf,  X_val, y_val)
rmse_xgb = evaluate("XGBoost",          model_xgb, X_val, y_val)

scores = {
    'Linear Regression': (rmse_lr,  model_lr),
    'Random Forest':     (rmse_rf,  model_rf),
    'XGBoost':           (rmse_xgb, model_xgb),
}

best_name  = min(scores, key=lambda k: scores[k][0])
best_model = scores[best_name][1]

print(f"\nBest Model: {best_name}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(os.path.join(OUTPUT_DIR, 'best_model.pkl'), 'wb') as f:
    pickle.dump({'model': best_model, 'features': list(X.columns)}, f)

print("Model saved to outputs/best_model.pkl")
