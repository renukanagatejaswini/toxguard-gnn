"""
ToxGuard-GNN: a multi-task, uncertainty-aware graph neural network with
substructure-level attribution for molecular toxicity and drug-safety
prediction.

Three components, each of which is an explicit contribution of the paper:

  1. EGINE encoder - edge-featured graph isomorphism message passing with
     residual connections and jumping-knowledge concatenation, so bond order,
     conjugation and ring membership take part in the message rather than only
     the atom descriptors.

  2. Toxicophore Attention Readout (TAR) - K learnable prototype queries
     cross-attend over the atom embeddings. Pooling therefore becomes a set of
     K prototype-conditioned graph vectors instead of a single mean, and the
     attention map alpha in R^{K x n_atoms} is a per-atom attribution that can
     be matched against curated structural-alert SMARTS (see attribution.py).

  3. Cross-Task Gated Fusion (CTGF) - a learned task embedding per endpoint
     attends over the K prototype vectors through a sigmoid gate, so endpoints
     with few actives borrow evidence from correlated endpoints without the
     negative transfer that a fully shared trunk produces.

  4. Evidential heads - each endpoint emits non-negative evidence for the
     active and inactive class. These parameterise a Beta distribution, giving
     a predictive probability and an epistemic uncertainty u = 2/S in a single
     forward pass, with no ensembling and no sampling. Selective prediction
     (abstention) is driven by u.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool
from torch_geometric.utils import softmax


# --------------------------------------------------------------------------- #
# 1. Edge-featured GINE convolution
# --------------------------------------------------------------------------- #

class EGINEConv(MessagePassing):
    """GINE convolution with an explicit bond-feature projection.

        h_v' = MLP( (1 + eps) * h_v + sum_{u in N(v)} ReLU( h_u + W_e e_uv ) )
    """

    def __init__(self, dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__(aggr="add")
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_proj = nn.Linear(edge_dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.BatchNorm1d(2 * dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )

    def forward(self, x, edge_index, edge_attr):
        e = self.edge_proj(edge_attr)
        out = self.propagate(edge_index, x=x, edge_attr=e)
        return self.mlp((1.0 + self.eps) * x + out)

    def message(self, x_j, edge_attr):
        return F.relu(x_j + edge_attr)


class EGINEEncoder(nn.Module):
    """Stack of EGINE layers with residual links and jumping knowledge."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden: int = 300,
        num_layers: int = 5,
        dropout: float = 0.1,
        jk: str = "cat",
    ):
        super().__init__()
        self.jk = jk
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(
            [EGINEConv(hidden, edge_dim, dropout) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden * num_layers if jk == "cat" else hidden

    def forward(self, x, edge_index, edge_attr) -> torch.Tensor:
        h = self.input_proj(x)
        states = []
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, edge_attr)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new                      # residual
            states.append(h)
        if self.jk == "cat":
            return torch.cat(states, dim=-1)
        if self.jk == "max":
            return torch.stack(states, dim=0).max(dim=0).values
        return states[-1]


# --------------------------------------------------------------------------- #
# 2. Toxicophore Attention Readout
# --------------------------------------------------------------------------- #

class ToxicophoreAttentionReadout(nn.Module):
    """K learnable prototype queries cross-attend over atom embeddings.

    Returns
    -------
    proto : (B, K, d)   prototype-conditioned graph embeddings
    alpha : (N, K)      per-atom attention weight for each prototype, softmaxed
                        within each molecule (the attribution map)
    """

    def __init__(self, node_dim: int, dim: int = 256, num_prototypes: int = 8,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.K = num_prototypes
        self.h = heads
        self.dh = dim // heads
        self.dim = dim

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, dim) * 0.02)
        self.k_proj = nn.Linear(node_dim, dim)
        self.v_proj = nn.Linear(node_dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, batch: torch.Tensor, num_graphs: int):
        N = h.size(0)
        k = self.k_proj(h).view(N, self.h, self.dh)          # (N, h, dh)
        v = self.v_proj(h).view(N, self.h, self.dh)
        q = self.q_proj(self.prototypes).view(self.K, self.h, self.dh)

        # score[n, K, h] = <k[n,h,:], q[K,h,:]> / sqrt(dh)
        score = torch.einsum("nhd,khd->nkh", k, q) / (self.dh ** 0.5)

        # softmax over the atoms of each molecule, independently per prototype
        # and head. `softmax` from PyG is a segment-wise softmax keyed on batch.
        attn = softmax(score, batch, num_nodes=N, dim=0)      # (N, K, h)
        attn = self.dropout(attn)

        # weighted sum of values within each molecule
        weighted = attn.unsqueeze(-1) * v.unsqueeze(1)        # (N, K, h, dh)
        weighted = weighted.reshape(N, self.K * self.dim)
        # global_add_pool only accepts 2-D input, so pool flat and reshape back
        proto = global_add_pool(weighted, batch, size=num_graphs)
        proto = proto.view(num_graphs, self.K, self.dim)       # (B, K, d)

        proto = self.out_proj(proto)
        proto = self.norm(proto)

        alpha = attn.mean(dim=-1)                             # (N, K) for export
        return proto, alpha


# --------------------------------------------------------------------------- #
# 3. Cross-Task Gated Fusion
# --------------------------------------------------------------------------- #

class CrossTaskGatedFusion(nn.Module):
    """Each task embedding attends over the K prototype vectors through a gate.

    z_t = sum_k softmax_k( <w_t, p_k> ) * ( g_t(p_k) * p_k )

    The sigmoid gate g_t lets a task suppress prototypes that are irrelevant to
    it, which is what keeps a sparse endpoint from being dominated by the
    gradients of data-rich endpoints.
    """

    def __init__(self, dim: int, num_tasks: int, task_dim: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.task_emb = nn.Embedding(num_tasks, task_dim)
        self.task_q = nn.Linear(task_dim, dim)
        self.gate = nn.Sequential(nn.Linear(task_dim + dim, dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.num_tasks = num_tasks

    def forward(self, proto: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, d = proto.shape
        t_emb = self.task_emb.weight                          # (T, task_dim)
        q = self.task_q(t_emb)                                # (T, d)

        score = torch.einsum("bkd,td->btk", proto, q) / (d ** 0.5)
        w = torch.softmax(score, dim=-1)                      # (B, T, K)

        t_exp = t_emb.unsqueeze(0).unsqueeze(2).expand(B, self.num_tasks, K, -1)
        p_exp = proto.unsqueeze(1).expand(B, self.num_tasks, K, d)
        g = self.gate(torch.cat([t_exp, p_exp], dim=-1))      # (B, T, K, d)

        z = (w.unsqueeze(-1) * g * p_exp).sum(dim=2)          # (B, T, d)
        return self.norm(self.dropout(z)), w


# --------------------------------------------------------------------------- #
# 4. Evidential binary heads
# --------------------------------------------------------------------------- #

class EvidentialHeads(nn.Module):
    """Per-task evidence for {inactive, active}, parameterising a Beta posterior.

    alpha = evidence + 1,  S = alpha_0 + alpha_1,
    p(active) = alpha_1 / S,  u = 2 / S  (vacuity / epistemic uncertainty)
    """

    def __init__(self, dim: int, num_tasks: int, hidden: int = 128,
                 dropout: float = 0.1, evidence: str = "softplus"):
        super().__init__()
        self.num_tasks = num_tasks
        self.evidence = evidence
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # one 2-logit head per task, kept as a grouped linear for speed
        self.head = nn.Parameter(torch.randn(num_tasks, hidden, 2) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_tasks, 2))

    def _evidence(self, x: torch.Tensor) -> torch.Tensor:
        if self.evidence == "softplus":
            return F.softplus(x)
        if self.evidence == "exp":
            return torch.exp(torch.clamp(x, -10.0, 10.0))
        return F.relu(x)

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        # z: (B, T, d)
        h = self.mlp(z)                                       # (B, T, hidden)
        logits = torch.einsum("bth,tho->bto", h, self.head) + self.bias
        ev = self._evidence(logits)                           # (B, T, 2)
        alpha = ev + 1.0
        S = alpha.sum(dim=-1)                                 # (B, T)
        prob = alpha[..., 1] / S                              # P(active)
        unc = 2.0 / S                                         # vacuity in (0, 1]
        return {"alpha": alpha, "prob": prob, "uncertainty": unc, "evidence": ev}


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #

class ToxGuardGNN(nn.Module):
    """The complete proposed model."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        num_tasks: int,
        hidden: int = 300,
        num_layers: int = 5,
        readout_dim: int = 256,
        num_prototypes: int = 8,
        heads: int = 4,
        head_hidden: int = 128,
        task_dim: int = 64,
        dropout: float = 0.1,
        use_tar: bool = True,
        use_ctgf: bool = True,
        use_evidential: bool = True,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.use_tar = use_tar
        self.use_ctgf = use_ctgf
        self.use_evidential = use_evidential

        self.encoder = EGINEEncoder(
            in_dim, edge_dim, hidden=hidden, num_layers=num_layers, dropout=dropout
        )
        node_dim = self.encoder.out_dim

        if use_tar:
            self.readout = ToxicophoreAttentionReadout(
                node_dim, dim=readout_dim, num_prototypes=num_prototypes,
                heads=heads, dropout=dropout,
            )
            rep_dim = readout_dim
        else:
            # ablation A1: mean pooling instead of toxicophore attention
            self.readout = None
            self.pool_proj = nn.Linear(node_dim, readout_dim)
            rep_dim = readout_dim

        if use_ctgf:
            self.fusion = CrossTaskGatedFusion(
                rep_dim, num_tasks, task_dim=task_dim, dropout=dropout
            )
        else:
            self.fusion = None

        if use_evidential:
            self.heads = EvidentialHeads(
                rep_dim, num_tasks, hidden=head_hidden, dropout=dropout
            )
        else:
            # ablation A3: plain sigmoid heads, no uncertainty
            self.heads = None
            self.plain = nn.Sequential(
                nn.Linear(rep_dim, head_hidden), nn.ReLU(), nn.Dropout(dropout),
            )
            self.plain_out = nn.Parameter(torch.randn(num_tasks, head_hidden) * 0.02)
            self.plain_bias = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, data, return_attention: bool = False) -> Dict[str, torch.Tensor]:
        x, ei, ea, batch = data.x, data.edge_index, data.edge_attr, data.batch
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        h = self.encoder(x, ei, ea)

        alpha_map = None
        if self.use_tar:
            proto, alpha_map = self.readout(h, batch, num_graphs)      # (B, K, d)
        else:
            pooled = self.pool_proj(global_mean_pool(h, batch, size=num_graphs))
            proto = pooled.unsqueeze(1)                                # (B, 1, d)

        if self.use_ctgf:
            z, task_w = self.fusion(proto)                             # (B, T, d)
        else:
            z = proto.mean(dim=1, keepdim=True).expand(-1, self.num_tasks, -1)
            task_w = None

        if self.use_evidential:
            out = self.heads(z)
        else:
            hh = self.plain(z)
            logit = torch.einsum("bth,th->bt", hh, self.plain_out) + self.plain_bias
            out = {
                "logit": logit,
                "prob": torch.sigmoid(logit),
                "uncertainty": torch.zeros_like(logit),
                "alpha": None,
            }

        if return_attention:
            out["atom_attention"] = alpha_map
            out["task_prototype_weights"] = task_w
        return out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_toxguard(in_dim: int, edge_dim: int, num_tasks: int, **kw) -> ToxGuardGNN:
    """Factory used by train.py and by the ablation runner."""
    return ToxGuardGNN(in_dim=in_dim, edge_dim=edge_dim, num_tasks=num_tasks, **kw)
