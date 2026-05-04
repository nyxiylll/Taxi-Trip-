import pandas as pd
import numpy as np
import pickle
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

with open(os.path.join(OUTPUT_DIR, 'best_model.pkl'), 'rb') as f:
    bundle = pickle.load(f)

model    = bundle['model']
features = bundle['features']

print("Model loaded!")
print("It expects these input columns:", features)

test = pd.read_csv(os.path.join(OUTPUT_DIR, 'test_clean.csv'))

X_test = test[features]

predictions = model.predict(X_test)

predictions = np.clip(predictions, 0, None)

print(f"\nGenerated {len(predictions)} predictions")
print(f"Min: {predictions.min():.2f} miles")
print(f"Max: {predictions.max():.2f} miles")
print(f"Avg: {predictions.mean():.2f} miles")

submission = pd.DataFrame({'trip_distance_miles': predictions})
submission.to_csv(os.path.join(OUTPUT_DIR, 'submission.csv'), index=False)

print("\nSubmission saved to outputs/submission.csv")
print(submission.head(10))
