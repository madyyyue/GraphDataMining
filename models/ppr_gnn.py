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


def build_sym_adj(edge_index, num_nodes):
    """带自环对称度归一化算子 A_sym = D~^{-1/2} (A + I) D~^{-1/2}"""
    adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes))
    adj = adj.to_symmetric().set_diag()
    deg = adj.sum(dim=1).to(torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    return deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)


def build_rw_adj(edge_index, num_nodes):
    """无自环行随机游走均值算子 P_rw = D^{-1} A"""
    adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes))
    adj = adj.to_symmetric()
    deg = adj.sum(dim=1).to(torch.float)
    deg_inv = deg.pow(-1.0)
    deg_inv[deg_inv == float("inf")] = 0.0
    return deg_inv.view(-1, 1) * adj


def precompute_ppr_features(x, edge_index, num_nodes, K=10, prop_mode="sym", l2_norm=False):
    """
    在 CPU 上离线预计算多跳传播特征序列 [X^{(0)}, X^{(1)}, ..., X^{(K)}]。
    参数:
      - prop_mode:
          'sym'  : 对称度归一化 A_sym = D~^{-1/2} (A + I) D~^{-1/2}（默认，兼容原版）
          'rw'   : 无自环行均值算子 P_rw = D^{-1} A（改进一）
          'dual' : 双算子拼接 [P_rw^k X || A_sym^k X]（改进一 SIGN 双视角）
      - l2_norm: 是否对每一跳特征按节点行向量执行 L2 单位球归一化 F.normalize(p=2, dim=-1)，
                 消除高连接训练节点与低连接长尾测试节点之间的跨度数模长偏移（改进一）。
    """
    if prop_mode in ("sym", "rw"):
        adj = build_sym_adj(edge_index, num_nodes) if prop_mode == "sym" else build_rw_adj(edge_index, num_nodes)
        f0 = F.normalize(x, p=2, dim=-1) if l2_norm else x
        feats = [f0]
        cur = x
        for _ in range(K):
            cur = adj @ cur
            feats.append(F.normalize(cur, p=2, dim=-1) if l2_norm else cur)
        return feats

    if prop_mode == "dual":
        adj_rw = build_rw_adj(edge_index, num_nodes)
        adj_sym = build_sym_adj(edge_index, num_nodes)
        x0 = F.normalize(x, p=2, dim=-1) if l2_norm else x
        feats = [torch.cat([x0, x0], dim=-1)]
        cur_rw, cur_sym = x, x
        for _ in range(K):
            cur_rw = adj_rw @ cur_rw
            cur_sym = adj_sym @ cur_sym
            f_rw = F.normalize(cur_rw, p=2, dim=-1) if l2_norm else cur_rw
            f_sym = F.normalize(cur_sym, p=2, dim=-1) if l2_norm else cur_sym
            feats.append(torch.cat([f_rw, f_sym], dim=-1))
        return feats

    raise ValueError(f"Unsupported prop_mode: {prop_mode}")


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

    def forward(self, hop_feats, *, return_weights=False):
        if len(hop_feats) != len(self.hop_projs):
            raise ValueError("Expected one input per retained hop")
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
        logits = self.classifier(h)
        if return_weights:
            attention = weights if self.node_gate else w.expand(stacked.size(0), -1, -1)
            return logits, attention.squeeze(-1)
        return logits
