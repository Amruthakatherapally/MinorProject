# multi_zone_inference.py
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import importlib.util

# --------------------------
# Paths
# --------------------------
project_path = r"F:\COE\GEFCOM2012_Data\spatio_temporal_forecasting_template"
outputs_path = os.path.join(project_path, "outputs", "multi_zone_v3")
os.makedirs(outputs_path, exist_ok=True)

# --------------------------
# Dynamic import of preprocessing.py (if needed)
# --------------------------
preprocessing_path = os.path.join(project_path, "utils", "preprocessing.py")
spec = importlib.util.spec_from_file_location("preprocessing", preprocessing_path)
preprocessing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocessing)

# --------------------------
# Load preprocessed data
# --------------------------
preprocessed_data_path = os.path.join(project_path, "data", "preprocessed_data.csv")
df = pd.read_csv(preprocessed_data_path)

# Ensure 'zone_id' exists
if 'zone_id' not in df.columns:
    df['zone_id'] = 1

zone_ids = df['zone_id'].unique()
feature_cols = ['avg_load','avg_temp','hour','dayofweek','month','year']
input_size = len(feature_cols)

# --------------------------
# Load trained model
# --------------------------
from models.gcn_tcn_model import SpatioTemporalModel
hidden_channels = 32

# Load model trained for horizon=1
model = SpatioTemporalModel(
    num_nodes=1,
    in_feats=input_size,
    hidden_channels=hidden_channels,
    horizon=1
)
model_path = os.path.join(project_path, "models", "spatio_temporal_model.pth")
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()
print("✅ Model loaded successfully")

# --------------------------
# Multi-zone inference
# --------------------------
metrics_list = []
all_predictions = []

print("🚀 Running inference for each zone...")
for zone in tqdm(zone_ids, desc="Zones Completed"):
    zone_df = df[df['zone_id'] == zone].copy()

    # Ensure all features are numeric and fill NaNs
    for col in feature_cols:
        zone_df[col] = pd.to_numeric(zone_df[col], errors='coerce').fillna(0.0)

    # Input tensor: [batch, num_nodes=1, time_steps=1, in_feats]
    inputs = torch.tensor(zone_df[feature_cols].values, dtype=torch.float32).view(len(zone_df), 1, 1, input_size)

    # Run inference
    with torch.no_grad():
        preds = model(inputs, torch.eye(1))

    preds_np = preds.numpy().flatten()
    zone_df['predicted_load'] = preds_np
    all_predictions.append(zone_df[['datetime','zone_id','predicted_load']])

    # Save per-zone predictions CSV
    pred_csv = os.path.join(outputs_path, f'zone_{zone}_predictions.csv')
    zone_df[['datetime','zone_id','predicted_load']].to_csv(pred_csv, index=False)
    
    # Plot forecast
    plt.figure(figsize=(12,5))
    plt.plot(pd.to_datetime(zone_df['datetime']), zone_df['avg_load'], label='Actual Load')
    plt.plot(pd.to_datetime(zone_df['datetime']), zone_df['predicted_load'], label='Predicted Load')
    plt.title(f'Zone {zone} Load Forecast')
    plt.xlabel('Datetime')
    plt.ylabel('Load')
    plt.legend()
    plt.tight_layout()
    plot_file = os.path.join(outputs_path, f'zone_{zone}_forecast.png')
    plt.savefig(plot_file)
    plt.close()

    # Evaluation metrics
    zone_true = zone_df['avg_load'].values
    zone_pred = preds_np
    zone_true_safe = np.where(zone_true==0, 1e-6, zone_true)

    mae = np.mean(np.abs(zone_true - zone_pred))
    rmse = np.sqrt(np.mean((zone_true - zone_pred)**2))
    mape = np.mean(np.abs((zone_true - zone_pred)/zone_true_safe)) * 100
    metrics_list.append({'zone_id': zone, 'MAE': mae, 'RMSE': rmse, 'MAPE (%)': mape})

# Save all predictions combined
all_preds_df = pd.concat(all_predictions, axis=0)
all_preds_file = os.path.join(outputs_path, "multi_zone_predictions.csv")
all_preds_df.to_csv(all_preds_file, index=False)

# Save metrics
metrics_df = pd.DataFrame(metrics_list)
metrics_file = os.path.join(outputs_path, "multi_zone_evaluation_metrics.csv")
metrics_df.to_csv(metrics_file, index=False)

print("✅ All predictions and metrics saved successfully")
