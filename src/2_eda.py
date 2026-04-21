import pandas as pd
import matplotlib.pyplot as plt
import os

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ── Load the cleaned training data ─────────────────────────────────────────────
train = pd.read_csv(os.path.join(OUTPUT_DIR, 'train_clean.csv'))

os.makedirs(FIGURES_DIR, exist_ok=True)

# ── PLOT 1: How is trip distance distributed? ──────────────────────────────────
# This shows us: are most trips short? long? or somewhere in the middle?
plt.figure(figsize=(8, 4))
plt.hist(train['trip_distance_miles'], bins=50, color='steelblue', edgecolor='white')
plt.title('How far do taxis travel?')
plt.xlabel('Trip Distance (miles)')
plt.ylabel('Number of Trips')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'plot1_distance_distribution.png'))
plt.close()
print("Saved plot 1")

# ── PLOT 2: Does the time of day affect trip distance? ─────────────────────────
# Group all trips by hour, then take the average distance for each hour
avg_by_hour = train.groupby('pickup_hour')['trip_distance_miles'].mean()

plt.figure(figsize=(10, 4))
plt.plot(avg_by_hour.index, avg_by_hour.values, marker='o', color='darkorange')
plt.title('Average Trip Distance by Hour of Day')
plt.xlabel('Hour (0=midnight, 12=noon)')
plt.ylabel('Avg Distance (miles)')
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'plot2_distance_by_hour.png'))
plt.close()
print("Saved plot 2")

# ── PLOT 3: Haversine distance vs actual trip distance ─────────────────────────
# This is very useful — we want to see if haversine_miles is a good predictor
plt.figure(figsize=(6, 6))
plt.scatter(train['haversine_miles'], train['trip_distance_miles'],
            alpha=0.1, s=5, color='purple')
plt.title('Haversine Distance vs Actual Trip Distance')
plt.xlabel('Haversine (straight-line) miles')
plt.ylabel('Actual Trip Distance (miles)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'plot3_haversine_vs_actual.png'))
plt.close()
print("Saved plot 3")

# ── PLOT 4: Distance by traffic level ─────────────────────────────────────────
avg_by_traffic = train.groupby('traffic')['trip_distance_miles'].mean()

plt.figure(figsize=(6, 4))
plt.bar(['Low (0)', 'Medium (1)', 'High (2)'], avg_by_traffic.values, color=['green', 'orange', 'red'])
plt.title('Average Trip Distance by Traffic Level')
plt.xlabel('Traffic Congestion Level')
plt.ylabel('Avg Distance (miles)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'plot4_distance_by_traffic.png'))
plt.close()
print("Saved plot 4")

print("\nAll 4 plots saved to outputs/figures/")
