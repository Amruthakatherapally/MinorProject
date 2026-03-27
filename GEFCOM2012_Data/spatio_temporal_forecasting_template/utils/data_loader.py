# utils/data_loader.py
import pandas as pd
import torch
from torch.utils.data import Dataset

# --------------------------
# CSV Loading Functions
# --------------------------
def load_load_history(path):
    df = pd.read_csv(path)
    df.iloc[:, 4:] = df.iloc[:, 4:].apply(lambda x: x.str.replace(',', '').astype(float))
    return df

def load_temperature_history(path):
    df = pd.read_csv(path)
    df.iloc[:, 4:] = df.iloc[:, 4:].apply(lambda x: x.str.replace(',', '').astype(float))
    return df

def load_holidays(path):
    return pd.read_csv(path)

# --------------------------
# PyTorch Dataset for Forecasting
# --------------------------
class LoadForecastDataset(Dataset):
    """
    PyTorch Dataset for spatio-temporal load forecasting.
    Inputs:
        X: [num_samples, num_nodes, num_features]
        Y: [num_samples, num_nodes]
        seq_len: input sequence length
        horizon: forecast horizon
    """
    def __init__(self, X, Y, seq_len, horizon):
        self.X = X
        self.Y = Y
        self.seq_len = seq_len
        self.horizon = horizon

    def __len__(self):
        return len(self.X) - self.seq_len - self.horizon + 1

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_len]      # [seq_len, num_nodes, num_features]
        y_seq = self.Y[idx + self.seq_len : idx + self.seq_len + self.horizon]  # [horizon, num_nodes]
        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_seq, dtype=torch.float32)
