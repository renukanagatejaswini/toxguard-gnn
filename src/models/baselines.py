"""
Baseline models for the comparison suite.

Graph baselines (this file), all trained with the identical masked-BCE
objective, scaffold split, optimiser and schedule as the proposed model so the
comparison isolates the architecture:

    GCN        Kipf & Welling spectral convolution, mean pooling
    GAT        Velickovic graph attention, mean pooling
    GIN        Xu et al. graph isomorphism network (no edge features)
    MPNN       Gilmer et al. message passing with NNConv edge networks
    AttentiveFP  Xiong et al., taken from torch_geometric.nn.models

Fingerprint baselines (ECFP4 + Random Forest, ECFP4 + SVM) live in
baselines_fp.py because they are fitted with scikit-learn, not torch.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    NNConv,
    global_mean_pool,
)

try:
    from torch_geometric.nn.models import AttentiveFP as _AttentiveFP
    _HAS_ATTENTIVEFP = True
except Exception:  # pragma: no cover - older PyG
    _HAS_ATTENTIVEFP = False


class _MultiTaskHead(nn.Module):
    """Shared trunk + per-task logit, the standard multi-task baseline head."""

    def __init__(self, dim: int, num_tasks: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_tasks),
        )

    def forward(self, g):
        return self.net(g)


class GCNBaseline(nn.Module):
    def __init__(self, in_dim, num_tasks, hidden=300, num_layers=5, dropout=0.1, **_):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = _MultiTaskHead(hidden, num_tasks, dropout=dropout)

    def forward(self, data, **_) -> Dict[str, torch.Tensor]:
        h = self.proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h = F.dropout(F.relu(norm(conv(h, data.edge_index))), self.dropout, self.training)
        logit = self.head(global_mean_pool(h, data.batch))
        return {"logit": logit, "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit)}


class GATBaseline(nn.Module):
    def __init__(self, in_dim, num_tasks, hidden=300, num_layers=5, heads=4,
                 dropout=0.1, **_):
        super().__init__()
        assert hidden % heads == 0
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            GATConv(hidden, hidden // heads, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = _MultiTaskHead(hidden, num_tasks, dropout=dropout)

    def forward(self, data, **_) -> Dict[str, torch.Tensor]:
        h = self.proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h = F.dropout(F.elu(norm(conv(h, data.edge_index))), self.dropout, self.training)
        logit = self.head(global_mean_pool(h, data.batch))
        return {"logit": logit, "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit)}


class GINBaseline(nn.Module):
    def __init__(self, in_dim, num_tasks, hidden=300, num_layers=5, dropout=0.1, **_):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        convs = []
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.BatchNorm1d(2 * hidden),
                nn.ReLU(), nn.Linear(2 * hidden, hidden),
            )
            convs.append(GINConv(mlp, train_eps=True))
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.dropout = dropout
        self.head = _MultiTaskHead(hidden, num_tasks, dropout=dropout)

    def forward(self, data, **_) -> Dict[str, torch.Tensor]:
        h = self.proj(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h = F.dropout(F.relu(norm(conv(h, data.edge_index))), self.dropout, self.training)
        logit = self.head(global_mean_pool(h, data.batch))
        return {"logit": logit, "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit)}


class MPNNBaseline(nn.Module):
    """Gilmer-style MPNN: edge-conditioned NNConv + GRU state update."""

    def __init__(self, in_dim, edge_dim, num_tasks, hidden=128, num_steps=4,
                 dropout=0.1, **_):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        edge_net = nn.Sequential(
            nn.Linear(edge_dim, 64), nn.ReLU(), nn.Linear(64, hidden * hidden),
        )
        self.conv = NNConv(hidden, hidden, edge_net, aggr="mean")
        self.gru = nn.GRU(hidden, hidden)
        self.num_steps = num_steps
        self.head = _MultiTaskHead(hidden, num_tasks, dropout=dropout)

    def forward(self, data, **_) -> Dict[str, torch.Tensor]:
        h = F.relu(self.proj(data.x))
        state = h.unsqueeze(0)
        for _ in range(self.num_steps):
            m = F.relu(self.conv(h, data.edge_index, data.edge_attr))
            h, state = self.gru(m.unsqueeze(0), state)
            h = h.squeeze(0)
        logit = self.head(global_mean_pool(h, data.batch))
        return {"logit": logit, "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit)}


class AttentiveFPBaseline(nn.Module):
    def __init__(self, in_dim, edge_dim, num_tasks, hidden=256, num_layers=3,
                 num_timesteps=3, dropout=0.1, **_):
        super().__init__()
        if not _HAS_ATTENTIVEFP:
            raise ImportError("torch_geometric>=2.0 with AttentiveFP is required")
        self.net = _AttentiveFP(
            in_channels=in_dim, hidden_channels=hidden, out_channels=num_tasks,
            edge_dim=edge_dim, num_layers=num_layers,
            num_timesteps=num_timesteps, dropout=dropout,
        )

    def forward(self, data, **_) -> Dict[str, torch.Tensor]:
        logit = self.net(data.x, data.edge_index, data.edge_attr, data.batch)
        return {"logit": logit, "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit)}


BASELINE_REGISTRY = {
    "gcn": GCNBaseline,
    "gat": GATBaseline,
    "gin": GINBaseline,
    "mpnn": MPNNBaseline,
    "attentivefp": AttentiveFPBaseline,
}


def build_baseline(name: str, in_dim: int, edge_dim: int, num_tasks: int, **kw):
    name = name.lower()
    if name not in BASELINE_REGISTRY:
        raise ValueError(f"unknown baseline {name!r}; have {list(BASELINE_REGISTRY)}")
    cls = BASELINE_REGISTRY[name]
    if name in ("mpnn", "attentivefp"):
        return cls(in_dim=in_dim, edge_dim=edge_dim, num_tasks=num_tasks, **kw)
    return cls(in_dim=in_dim, num_tasks=num_tasks, **kw)
