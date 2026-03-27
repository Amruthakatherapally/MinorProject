# main.py
# Entry point for training the spatio-temporal model (stable version)

import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from models.gcn_tcn_model import SpatioTemporalModel
from sklearn.preprocessing import StandardScaler
import os

# -----------------------------
# Helper functions
# -----------------------------
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_adj_matrix(num_nodes):
    adj = np.ones((num_nodes, num_nodes)) - np.eye(num_nodes)
    return torch.tensor(adj, dtype=torch.float32)

def reshape_df(df):
    # Add zone_id if missing (temperature CSV)
    if 'zone_id' not in df.columns:
        df['zone_id'] = 1

    df_long = pd.melt(
        df,
        id_vars=['zone_id', 'year', 'month', 'day'],
        value_vars=[f'h{i}' for i in range(1, 25)],
        var_name='hour',
        value_name='value'
    )
    df_long['hour'] = df_long['hour'].str.extract(r'h(\d+)').astype(int)
    df_long['datetime'] = pd.to_datetime(df_long[['year', 'month', 'day']]) + \
        pd.to_timedelta(df_long['hour'] - 1, unit='h')
    return df_long[['zone_id', 'datetime', 'value']]

# -----------------------------
# Dataset class
# -----------------------------
class LoadForecastDataset(torch.utils.data.Dataset):
    def __init__(self, X, Y, seq_len, horizon):
        self.X = X
        self.Y = Y
        self.seq_len = seq_len
        self.horizon = horizon

    def __len__(self):
        return len(self.X) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx):
        x = self.X[idx:idx + self.seq_len]
        y = self.Y[idx + self.seq_len:idx + self.seq_len + self.horizon]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

# -----------------------------
# Main
# -----------------------------
def main():
    set_seed(42)

    # Paths
    DATA_DIR = 'data'
    load_path = os.path.join(DATA_DIR, 'Load_history.csv')
    temp_path = os.path.join(DATA_DIR, 'temperature_history.csv')

    # Load CSVs
    print("Loading data...")
    load_df = pd.read_csv(load_path)
    temp_df = pd.read_csv(temp_path)

    # Clean numeric columns
    print("Preprocessing data...")
    for df in [load_df, temp_df]:
        for col in df.columns[4:]:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(',', '', regex=False),
                errors='coerce'
            )
    load_df.fillna(method='ffill', inplace=True)
    temp_df.fillna(method='ffill', inplace=True)

    # Convert to long format
    load_ts = reshape_df(load_df).rename(columns={'value': 'load'})
    temp_ts = reshape_df(temp_df).rename(columns={'value': 'temperature'})

    # Broadcast temperature to all load zones
    zone_ids = load_ts['zone_id'].unique()
    temp_list = []
    for t in temp_ts['datetime'].unique():
        temp_val = temp_ts[temp_ts['datetime'] == t]['temperature'].values[0]
        for z in zone_ids:
            temp_list.append({'zone_id': z, 'datetime': t, 'temperature': temp_val})
    temp_ts_expanded = pd.DataFrame(temp_list)

    # Merge load and temperature
    merged_df = pd.merge(load_ts, temp_ts_expanded, on=['zone_id', 'datetime'])

    # Add dummy holiday feature
    merged_df['is_holiday'] = 0

    # Zone mapping
    zone_list = sorted(merged_df['zone_id'].unique())
    zone_to_idx = {z: i for i, z in enumerate(zone_list)}
    merged_df['zone_idx'] = merged_df['zone_id'].map(zone_to_idx)

    # Normalize features
    scaler_load = StandardScaler()
    scaler_temp = StandardScaler()

    merged_df['load'] = scaler_load.fit_transform(merged_df[['load']])
    merged_df['temperature'] = scaler_temp.fit_transform(merged_df[['temperature']])

    # Build feature/target tensors
    features, targets = [], []
    timestamps = sorted(merged_df['datetime'].unique())
    for t in timestamps:
        frame = merged_df[merged_df['datetime'] == t].sort_values('zone_idx')
        x = frame[['temperature', 'is_holiday']].values
        y = frame['load'].values
        features.append(x)
        targets.append(y)

    X = np.stack(features)  # [T, N, F]
    Y = np.stack(targets)   # [T, N]
    print(f"Feature shape: {X.shape}, Target shape: {Y.shape}")

    # Train/test split
    split_idx = int(0.8 * len(X))
    X_train, Y_train = X[:split_idx], Y[:split_idx]
    X_test, Y_test = X[split_idx:], Y[split_idx:]

    # Adjacency
    adj_tensor = create_adj_matrix(len(zone_list))

    # Dataset & loader
    seq_len, horizon = 24, 3
    train_dataset = LoadForecastDataset(X_train, Y_train, seq_len, horizon)
    test_dataset = LoadForecastDataset(X_test, Y_test, seq_len, horizon)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatioTemporalModel(
        num_nodes=len(zone_list),
        in_feats=2,
        hidden_channels=64,
        horizon=horizon
    ).to(device)
    adj_tensor = adj_tensor.to(device)

    # Optimizer & loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.MSELoss()

    # Training
    print("Starting training...")
    for epoch in range(20):
        model.train()
        total_loss = 0
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            pred = model(X_batch, adj_tensor)
            loss = loss_fn(pred, Y_batch.permute(0, 2, 1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            if torch.isnan(loss):
                print("⚠️ NaN detected, skipping batch")
                continue
            total_loss += loss.item()
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1:02d} - Train Loss: {avg_loss:.6f}")

    # Evaluation
    print("\nEvaluating model...")
    model.eval()
    mae, rmse = 0, 0
    with torch.no_grad():
        for X_batch, Y_batch in test_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            pred = model(X_batch, adj_tensor)
            mae += torch.mean(torch.abs(pred - Y_batch)).item()
            rmse += torch.sqrt(torch.mean((pred - Y_batch) ** 2)).item()
    mae /= len(test_loader)
    rmse /= len(test_loader)
    print(f"\n✅ Evaluation Results:\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}")

if __name__ == '__main__':
    main()
