# utils/utils.py
import numpy as np
import torch
import random

def create_adj_matrix(num_nodes):
    """
    Create a simple adjacency matrix for the GCN.
    Here we use fully connected matrix with self-loops.
    """
    adj = np.ones((num_nodes, num_nodes), dtype=np.float32)
    np.fill_diagonal(adj, 1.0)
    return adj

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
