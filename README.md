# Taxi Trip Distance Prediction 🚕

A complete, end-to-end Machine Learning project to predict **Taxi Trip Distance in Miles** using pickup/dropoff coordinates, timestamps, and trip metadata.

---

## 📁 Project Structure

```
TaxiTrip/
│
├── Dataset/
│   ├── Train.csv           ← Training data (14,699 rows)
│   ├── Test.csv            ← Test data for predictions
│   └── Submission.csv      ← Submission format template
│
├── EDA/
│   └── notebook.ipynb      ← Your original EDA notebook
│
├── src/                    ← All Python scripts
│   ├── 1_data_preprocessing.py   ← Load, clean, feature engineer
│   ├── 2_eda.py                   ← EDA charts & visualizations
│   ├── 3_model_training.py        ← Train & compare 3 models
│   ├── 4_generate_submission.py   ← Predict on test & save CSV
│   └── run_pipeline.py            ← Run ALL steps in one command
│
└── outputs/                ← Auto-created when you run the code
    ├── train_processed.csv
    ├── test_processed.csv
    ├── best_model.pkl
    ├── submission.csv      ← 🏆 Your final submission file
    └── figures/            ← All EDA plots saved as PNG
```

---

## 🚀 How to Run

### Option A — Run the entire pipeline at once
```bash
cd c:\Users\ASUS\Desktop\TaxiTrip
python src/run_pipeline.py
```

### Option B — Run each step separately
```bash
# Step 1: Load & preprocess the data
python src/1_data_preprocessing.py

# Step 2: Generate EDA visualizations (saved to outputs/figures/)
python src/2_eda.py

# Step 3: Train and compare models
python src/3_model_training.py

# Step 4: Generate the submission file
python src/4_generate_submission.py
```

---

## 🔧 Features Engineered

| Feature | Description |
|---|---|
| `haversine_miles` | Straight-line distance (miles) between pickup & dropoff |
| `delta_lat` / `delta_lon` | Directional movement (north/south, east/west) |
| `pickup_hour` | Hour of day (0–23) |
| `pickup_dayofweek` | Day of week (0=Mon, 6=Sun) |
| `pickup_month` | Month of the year |
| `trip_duration_min` | Duration in minutes (from datetime difference) |
| `congestion_encoded` | Traffic level encoded: low=0, medium=1, high=2 |
| Borough columns | One-hot encoded pickup/dropoff boroughs |

---

## 🤖 Models Compared

| Model | Notes |
|---|---|
| Linear Regression | Baseline |
| Random Forest | 200 trees, max_depth=12 |
| XGBoost | 500 estimators, lr=0.05 (if installed) |

The best model (lowest CV RMSE) is saved automatically.

---

## 📦 Requirements

```bash
pip install pandas numpy matplotlib scikit-learn xgboost
```
