import pandas as pd

# --------------------------
# 1️⃣ Reshape hourly data
# --------------------------
def reshape_hourly_data(df):
    """
    Converts wide-format hourly data (h1..h24) into long-format time series
    with a 'datetime' column.
    Handles cases where 'zone_id' may be missing (e.g., temperature data).
    """
    hourly_cols = [f'h{i}' for i in range(1, 25)]
    
    # Identify if 'zone_id' exists
    id_vars = ['year', 'month', 'day']
    if 'zone_id' in df.columns:
        id_vars.insert(0, 'zone_id')  # prepend zone_id if it exists
    else:
        df['zone_id'] = 1  # assign default zone_id if missing
        id_vars.insert(0, 'zone_id')
    
    # Melt to long format
    df_long = df.melt(
        id_vars=id_vars,
        value_vars=hourly_cols,
        var_name='hour',
        value_name='value'
    )
    
    # Extract numeric hour from 'h1'..'h24'
    df_long['hour'] = df_long['hour'].str.extract(r'(\d+)').astype(int)
    # Build datetime
    df_long['datetime'] = pd.to_datetime(df_long[['year','month','day']]) + pd.to_timedelta(df_long['hour'] - 1, unit='h')
    
    return df_long[['zone_id','datetime','value']]


# --------------------------
# 2️⃣ Preprocess load & temperature (updated)
# --------------------------
def preprocess_load_data(load_csv_path, temp_csv_path, output_csv_path):
    """
    Preprocess raw load and temperature CSVs to generate features required for the model:
    - avg_load
    - avg_temp
    - hour
    - dayofweek
    - month
    - year
    - zone_id (ensured for multi-zone)
    """

    # Load load CSV
    load_df = pd.read_csv(load_csv_path)
    load_long = reshape_hourly_data(load_df)
    load_long.rename(columns={'value':'avg_load'}, inplace=True)

    # Load temperature CSV
    temp_df = pd.read_csv(temp_csv_path)

    if all(col.startswith('h') for col in temp_df.columns if col.startswith('h')):
        temp_long = reshape_hourly_data(temp_df)
        temp_long.rename(columns={'value':'avg_temp'}, inplace=True)
    else:
        temp_long = temp_df.copy()
        if 'temperature' in temp_long.columns:
            temp_long.rename(columns={'temperature':'avg_temp'}, inplace=True)
        else:
            raise ValueError("Temperature CSV must have 'temperature' column or hourly columns h1..h24")
        # If temperature CSV has no zone_id, add it for merging
        if 'zone_id' not in temp_long.columns:
            temp_long['zone_id'] = 1  # assign zone 1 by default (or replicate for multi-zone)

    # Ensure zone_id exists in both load and temp for merge
    if 'zone_id' not in load_long.columns:
        load_long['zone_id'] = 1
    if 'zone_id' not in temp_long.columns:
        temp_long['zone_id'] = 1

    # Merge on datetime + zone_id
    merge_cols = ['datetime','zone_id']
    df = pd.merge(load_long, temp_long, on=merge_cols, how='left')

    # Extract datetime features
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year

    # Sort and reset index
    df.sort_values(['zone_id','datetime'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Save preprocessed CSV
    df.to_csv(output_csv_path, index=False)
    print(f"✅ Preprocessed data saved to: {output_csv_path}")
    
if __name__ == "__main__":
    load_csv_path = r"F:\COE\GEFCOM2012_Data\spatio_temporal_forecasting_template\data\Load_history.csv"
    temp_csv_path = r"F:\COE\GEFCOM2012_Data\spatio_temporal_forecasting_template\data\temperature_history.csv"
    output_csv_path = r"F:\COE\GEFCOM2012_Data\spatio_temporal_forecasting_template\data\preprocessed_data.csv"
    preprocess_load_data(load_csv_path, temp_csv_path, output_csv_path)


