# evaluation_and_plot.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Paths
# --------------------------
project_path = r"F:\COE\GEFCOM2012_Data\spatio_temporal_forecasting_template"
outputs_path = os.path.join(project_path, "outputs")
predictions_path = os.path.join(outputs_path, "predictions.csv")
preprocessed_data_path = os.path.join(project_path, "data", "preprocessed_data.csv")

# --------------------------
# 1️⃣ Load data
# --------------------------
pred_df = pd.read_csv(predictions_path)
true_df = pd.read_csv(preprocessed_data_path)

# Add datetime column to predictions
pred_df['datetime'] = true_df['datetime'].values

# If multiple zones exist, add zone_id
if 'zone_id' in true_df.columns:
    pred_df['zone_id'] = true_df['zone_id'].values
    zone_ids = pred_df['zone_id'].unique()
else:
    pred_df['zone_id'] = 1
    zone_ids = [1]  # single zone

# --------------------------
# 2️⃣ Save updated predictions
# --------------------------
pred_file = os.path.join(outputs_path, "multi_zone_predictions.csv")
pred_df.to_csv(pred_file, index=False)
print(f"✅ Updated predictions saved: {pred_file}")

# --------------------------
# 3️⃣ Compute Evaluation Metrics and Plot
# --------------------------
metrics_list = []

for zone in zone_ids:
    # Select rows for this zone
    if 'zone_id' in true_df.columns:
        zone_true = true_df[true_df['zone_id']==zone]['avg_load'].values
        zone_dates = pd.to_datetime(true_df[true_df['zone_id']==zone]['datetime'])
    else:
        zone_true = true_df['avg_load'].values
        zone_dates = pd.to_datetime(true_df['datetime'])

    zone_pred = pred_df[pred_df['zone_id']==zone]['predicted_load'].values

    mae = np.mean(np.abs(zone_true - zone_pred))
    rmse = np.sqrt(np.mean((zone_true - zone_pred)**2))
    zone_true_nonzero = np.where(zone_true==0, 1e-6, zone_true)  # replace 0 with tiny number
    mape = np.mean(np.abs((zone_true - zone_pred)/zone_true_nonzero)) * 100

    metrics_list.append({
        'zone_id': zone,
        'MAE': mae,
        'RMSE': rmse,
        'MAPE (%)': mape
    })

    # Plot
    plt.figure(figsize=(12,5))
    plt.plot(zone_dates, zone_true, label='Actual Load')
    plt.plot(zone_dates, zone_pred, label='Predicted Load')
    plt.title(f'Zone {zone} Load Forecast')
    plt.xlabel('Datetime')
    plt.ylabel('Load')
    plt.legend()
    plt.tight_layout()
    plot_file = os.path.join(outputs_path, f"zone_{zone}_forecast.png")
    plt.savefig(plot_file)
    plt.close()
    print(f"✅ Plot saved: {plot_file}")

# --------------------------
# 4️⃣ Save Metrics
# --------------------------
metrics_df = pd.DataFrame(metrics_list)
metrics_file = os.path.join(outputs_path, "evaluation_metrics.csv")
metrics_df.to_csv(metrics_file, index=False)
print(f"✅ Evaluation metrics saved: {metrics_file}")
