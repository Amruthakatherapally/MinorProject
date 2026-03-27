import pandas as pd
import os

# Load CSV
load_path = r"F:\COE\GEFCOM2012_Data\Load"
df = pd.read_csv(os.path.join(load_path, "Load_history.csv"))

# Combine year, month, day into a single datetime column
df['date'] = pd.to_datetime(df[['year', 'month', 'day']])

# Remove commas and convert h1 to h24 to numeric
hourly_cols = [f'h{i}' for i in range(1, 25)]
for col in hourly_cols:
    df[col] = df[col].str.replace(",", "").astype(float)

# Melt the hourly columns into long format
df_long = df.melt(
    id_vars=['zone_id', 'date'],
    value_vars=hourly_cols,
    var_name='hour',
    value_name='load'
)

# Convert hour column (h1, h2, ..., h24) to integer hours (0-23)
df_long['hour'] = df_long['hour'].str.extract('h(\d+)').astype(int) - 1

# Combine date and hour into one timestamp
df_long['timestamp'] = df_long['date'] + pd.to_timedelta(df_long['hour'], unit='h')

# Final clean dataframe
df_clean = df_long[['zone_id', 'timestamp', 'load']].sort_values(by=['zone_id', 'timestamp'])

# Show sample
print(df_clean.head())

df_clean.to_csv("cleaned_load_data.csv", index=False)
