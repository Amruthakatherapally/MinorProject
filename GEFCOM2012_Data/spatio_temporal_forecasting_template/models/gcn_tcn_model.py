# gcn_tcn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)

    def forward(self, x, adj):
        # x: [batch, num_nodes, in_feats]
        h = torch.matmul(adj, x)  # adjacency multiplication
        h = self.linear(h)
        return F.relu(h)

class TemporalConvNet(nn.Module):
    def __init__(self, in_channels, channels, kernel_size=2, dropout=0.2):
        super().__init__()
        layers = []
        prev_channels = in_channels
        for out_channels in channels:
            layers.append(nn.Conv1d(prev_channels, out_channels, kernel_size, padding=kernel_size-1))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_channels = out_channels
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x: [batch*num_nodes, in_channels, seq_len]
        return self.network(x)

class SpatioTemporalModel(nn.Module):
    def __init__(self, num_nodes, in_feats, hidden_channels, horizon=3):
        super().__init__()
        self.num_nodes = num_nodes
        self.gcn1 = GCNLayer(in_feats, hidden_channels)
        self.tcn = TemporalConvNet(hidden_channels, [32, 16])
        self.fc = nn.Linear(16, horizon)  # predict horizon steps per node

    def forward(self, x, adj):
        # x: [batch, seq_len, num_nodes, in_feats]
        batch_size, seq_len, num_nodes, in_feats = x.shape
        
        # Apply GCN per timestep
        x_gcn = []
        for t in range(seq_len):
            x_t = x[:, t, :, :]              # [batch, num_nodes, in_feats]
            h = self.gcn1(x_t, adj)         # [batch, num_nodes, hidden_channels]
            x_gcn.append(h)
        x_gcn = torch.stack(x_gcn, dim=1)   # [batch, seq_len, num_nodes, hidden_channels]

        # Prepare for TCN: combine batch & node dims
        b, s, n, h = x_gcn.shape
        x_tcn = x_gcn.permute(0,2,3,1).contiguous() # [batch, num_nodes, hidden, seq_len]
        x_tcn = x_tcn.view(b*n, h, s)               # [batch*num_nodes, hidden, seq_len]

        tcn_out = self.tcn(x_tcn)                   # [batch*num_nodes, out_channels, seq_len]
        tcn_out = tcn_out[:, :, -1]                 # last timestep [batch*num_nodes, out_channels]

        out = self.fc(tcn_out)                      # [batch*num_nodes, horizon]
        out = out.view(b, n, -1)                    # [batch, num_nodes, horizon]
        return out
