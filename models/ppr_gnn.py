import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_sparse import SparseTensor


class AdaptivePPRGNN(nn.Module):
    """小图(Cora/Citeseer)端到端自适应 PPR-GNN，支持特征与传播双 Dropout"""

    def __init__(self, in_dim, hidden_dim, out_dim, K=10, alpha=0.1, dropout=0.5, prop_dropout=0.2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout
        self.prop_dropout = prop_dropout
        self.K = K
        init_w = alpha * (1 - alpha) ** torch.arange(K + 1, dtype=torch.float)
        init_w[-1] = (1 - alpha) ** K
        self.hop_weights = nn.Parameter(init_w)
        self._cached_edge_index = None
        self._cached_norm = None

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = self.lin2(x)

        if self._cached_edge_index is None or self._cached_edge_index.device != x.device:
            self._cached_edge_index, self._cached_norm = gcn_norm(
                edge_index, num_nodes=x.size(0), add_self_loops=True
            )
        row, col = self._cached_edge_index
        norm = self._cached_norm

        out = self.hop_weights[0] * h
        for k in range(1, self.K + 1):
            msg = h[col] * norm.unsqueeze(-1)
            h = torch.zeros_like(h).index_add_(0, row, msg)
            h_drop = F.dropout(h, p=self.prop_dropout, training=self.training)
            out = out + self.hop_weights[k] * h_drop
        return out


def precompute_ppr_features(x, edge_index, num_nodes, K=10):
    """在 CPU (96核/503GiB RAM) 上离线预计算 [X, A~X, ..., A~^K X]，实测 products 仅耗时 ~9.7s"""
    adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes))
    adj = adj.to_symmetric().set_diag()
    deg = adj.sum(dim=1).to(torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    adj = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)

    feats = [x]
    cur = x
    for _ in range(K):
        cur = adj @ cur
        feats.append(cur)
    return feats  # list of (K+1) tensors, each [N, F]


class DecoupledAdaptivePPR(nn.Module):
    """大图(Ogbn-products)解耦自适应多跳 PPR-GNN：零 OOM，支持节点级注意力门控融合"""

    def __init__(self, in_dim, hidden_dim, out_dim, K=10, alpha=0.1, dropout=0.5, node_gate=True):
        super().__init__()
        self.K = K
        self.dropout = dropout
        self.node_gate = node_gate
        self.hop_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
            for _ in range(K + 1)
        ])
        init_w = alpha * (1 - alpha) ** torch.arange(K + 1, dtype=torch.float)
        init_w[-1] = (1 - alpha) ** K
        self.hop_weights = nn.Parameter(init_w)
        if node_gate:
            self.gate_lin = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, hop_feats):
        # hop_feats: list of (K+1) batch tensors, each [B, in_dim]
        hs = [
            F.dropout(proj(f), p=self.dropout, training=self.training)
            for proj, f in zip(self.hop_projs, hop_feats)
        ]
        stacked = torch.stack(hs, dim=1)  # [B, K+1, H]
        if self.node_gate:
            gate_logits = self.gate_lin(stacked).squeeze(-1) + self.hop_weights.unsqueeze(0)
            weights = F.softmax(gate_logits, dim=-1).unsqueeze(-1)  # [B, K+1, 1]
            h = (stacked * weights).sum(dim=1)
        else:
            w = F.softmax(self.hop_weights, dim=0).view(1, -1, 1)
            h = (stacked * w).sum(dim=1)
        return self.classifier(h)
