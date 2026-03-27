import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned dataset (from previous step)
df = pd.read_csv("cleaned_load_data.csv", parse_dates=['timestamp'])

# Optional: filter one zone (for clarity)
zone_id = 1
df_zone = df[df['zone_id'] == zone_id]

# Plot full load time series
plt.figure(figsize=(16, 5))
plt.plot(df_zone['timestamp'], df_zone['load'], label=f'Zone {zone_id}')
plt.title(f"Hourly Load Time Series - Zone {zone_id}")
plt.xlabel("Time")
plt.ylabel("Load")
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.savefig(f"zone_{zone_id}_load_timeseries.png")
plt.show()

# Optional: Boxplot of load by hour of day
df_zone['hour'] = df_zone['timestamp'].dt.hour
plt.figure(figsize=(12, 6))
sns.boxplot(x='hour', y='load', data=df_zone)
plt.title(f"Hourly Load Distribution - Zone {zone_id}")
plt.xlabel("Hour of Day")
plt.ylabel("Load (MW)")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"zone_{zone_id}_hourly_boxplot.png")
plt.show()
