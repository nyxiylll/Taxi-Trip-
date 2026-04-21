import pandas as pd
import numpy as np
import os

# BASE_DIR = the TaxiTrip root folder, regardless of where you run the script from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Load the data ──────────────────────────────────────────────────────────────
# pd.read_csv() reads a CSV file and turns it into a table (called a DataFrame)
train = pd.read_csv(os.path.join(BASE_DIR, 'Dataset', 'Train.csv'))
test  = pd.read_csv(os.path.join(BASE_DIR, 'Dataset', 'Test.csv'))

print("Train size:", train.shape)   # (rows, columns)
print("Test size :", test.shape)

# ── Convert date columns from text to real dates ───────────────────────────────
# The dates are stored as text (e.g. "3/22/24 9:10"), we need to tell pandas
# they are dates so we can extract hour, day, etc.
train['pickup_datetime']  = pd.to_datetime(train['pickup_datetime'])
train['dropoff_datetime'] = pd.to_datetime(train['dropoff_datetime'])
test['pickup_datetime']   = pd.to_datetime(test['pickup_datetime'])
test['dropoff_datetime']  = pd.to_datetime(test['dropoff_datetime'])

# ── Create new useful columns (Feature Engineering) ───────────────────────────

# 1. What hour of the day was the pickup? (0 = midnight, 12 = noon)
train['pickup_hour'] = train['pickup_datetime'].dt.hour
test['pickup_hour']  = test['pickup_datetime'].dt.hour

# 2. What day of the week? (0 = Monday, 6 = Sunday)
train['pickup_day'] = train['pickup_datetime'].dt.dayofweek
test['pickup_day']  = test['pickup_datetime'].dt.dayofweek

# 3. How long was the trip in minutes?
train['trip_minutes'] = (train['dropoff_datetime'] - train['pickup_datetime']).dt.total_seconds() / 60
test['trip_minutes']  = (test['dropoff_datetime']  - test['pickup_datetime']).dt.total_seconds() / 60

# 4. Haversine Distance — the straight-line distance between 2 GPS points
#    This is the most important feature for predicting trip distance!
def haversine(lat1, lon1, lat2, lon2):
    # Convert degrees to radians (math requires radians)
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    distance_km = 2 * np.arcsin(np.sqrt(a)) * 6367
    return distance_km * 0.621371  # convert km to miles

train['haversine_miles'] = haversine(
    train['pickup_latitude'], train['pickup_longitude'],
    train['dropoff_latitude'], train['dropoff_longitude']
)
test['haversine_miles'] = haversine(
    test['pickup_latitude'], test['pickup_longitude'],
    test['dropoff_latitude'], test['dropoff_longitude']
)

# 5. Convert traffic level from text to a number
#    low=0, medium=1, high=2  (ML models need numbers, not text)
traffic_map = {'low': 0, 'medium': 1, 'high': 2}
train['traffic'] = train['traffic_congestion_level'].map(traffic_map)
test['traffic']  = test['traffic_congestion_level'].map(traffic_map)

# ── Choose which columns to use for training ───────────────────────────────────
# These are the INPUT columns the model will learn from
FEATURES = [
    'pickup_latitude', 'pickup_longitude',
    'dropoff_latitude', 'dropoff_longitude',
    'haversine_miles',      # bird's-eye distance
    'trip_minutes',         # how long the trip took
    'pickup_hour',          # what time of day
    'pickup_day',           # what day of week
    'passenger_count',      # number of passengers
    'traffic',              # traffic level
    'tolls_amount',
    'fare_estimate',
]

# This is the OUTPUT column the model needs to predict
TARGET = 'trip_distance_miles'

# ── Save the cleaned data ──────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

train[FEATURES + [TARGET]].to_csv(os.path.join(OUTPUT_DIR, 'train_clean.csv'), index=False)
test[FEATURES].to_csv(os.path.join(OUTPUT_DIR, 'test_clean.csv'), index=False)

print("Done! Cleaned files saved to outputs/")
print("Features used:", FEATURES)
