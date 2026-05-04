import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

train = pd.read_csv(os.path.join(BASE_DIR, 'Dataset', 'Train.csv'))
test  = pd.read_csv(os.path.join(BASE_DIR, 'Dataset', 'Test.csv'))

print("Train size:", train.shape)
print("Test size :", test.shape)

train['pickup_datetime']  = pd.to_datetime(train['pickup_datetime'])
train['dropoff_datetime'] = pd.to_datetime(train['dropoff_datetime'])
test['pickup_datetime']   = pd.to_datetime(test['pickup_datetime'])
test['dropoff_datetime']  = pd.to_datetime(test['dropoff_datetime'])

train['pickup_hour'] = train['pickup_datetime'].dt.hour
test['pickup_hour']  = test['pickup_datetime'].dt.hour

train['pickup_day'] = train['pickup_datetime'].dt.dayofweek
test['pickup_day']  = test['pickup_datetime'].dt.dayofweek

train['trip_minutes'] = (train['dropoff_datetime'] - train['pickup_datetime']).dt.total_seconds() / 60
test['trip_minutes']  = (test['dropoff_datetime']  - test['pickup_datetime']).dt.total_seconds() / 60

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    distance_km = 2 * np.arcsin(np.sqrt(a)) * 6367
    return distance_km * 0.621371

train['haversine_miles'] = haversine(
    train['pickup_latitude'], train['pickup_longitude'],
    train['dropoff_latitude'], train['dropoff_longitude']
)
test['haversine_miles'] = haversine(
    test['pickup_latitude'], test['pickup_longitude'],
    test['dropoff_latitude'], test['dropoff_longitude']
)

traffic_map = {'low': 0, 'medium': 1, 'high': 2}
train['traffic'] = train['traffic_congestion_level'].map(traffic_map)
test['traffic']  = test['traffic_congestion_level'].map(traffic_map)

FEATURES = [
    'pickup_latitude', 'pickup_longitude',
    'dropoff_latitude', 'dropoff_longitude',
    'haversine_miles',
    'trip_minutes',
    'pickup_hour',
    'pickup_day',
    'passenger_count',
    'traffic',
    'tolls_amount',
    'fare_estimate',
]

TARGET = 'trip_distance_miles'

OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

train[FEATURES + [TARGET]].to_csv(os.path.join(OUTPUT_DIR, 'train_clean.csv'), index=False)
test[FEATURES].to_csv(os.path.join(OUTPUT_DIR, 'test_clean.csv'), index=False)

print("Done! Cleaned files saved to outputs/")
print("Features used:", FEATURES)
