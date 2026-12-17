import networkx as nx
import community as community_louvain
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import kneighbors_graph
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_networkx


def build_augmented_views(data, k=10, svd_dim=128, use_struct_feats=True):
    """构建结构先验特征（PageRank + 节点度 + Louvain 社区）与特征 k-NN 辅助图"""
    if use_struct_feats:
        G = to_networkx(data, to_undirected=True)
        pr = nx.pagerank(G, alpha=0.85)
        pr_feat = torch.tensor([pr[i] for i in range(data.num_nodes)], dtype=torch.float).unsqueeze(1)
        # 标准化 PageRank 与 log-degree，避免量纲失衡
        pr_feat = (pr_feat - pr_feat.mean()) / (pr_feat.std() + 1e-6) * 0.1
        deg_feat = torch.tensor([G.degree[i] for i in range(data.num_nodes)], dtype=torch.float).unsqueeze(1)
        deg_feat = torch.log1p(deg_feat)
        deg_feat = (deg_feat - deg_feat.mean()) / (deg_feat.std() + 1e-6) * 0.1

        part = community_louvain.best_partition(G, random_state=42)
        num_comm = max(part.values()) + 1
        comm_ids = torch.tensor([part[i] for i in range(data.num_nodes)], dtype=torch.long)
        comm_oh = F.one_hot(comm_ids, num_classes=num_comm).float() * 0.1

        x_aug = torch.cat([data.x.cpu(), pr_feat, deg_feat, comm_oh], dim=1)
    else:
        x_aug = data.x.cpu()

    # SVD 降维后构造余弦相似度 Top-k 辅助图（对称化）
    svd = TruncatedSVD(n_components=min(svd_dim, data.x.size(1) - 1), random_state=42)
    x_svd = svd.fit_transform(data.x.cpu().numpy())
    knn = kneighbors_graph(x_svd, n_neighbors=k, mode="connectivity", metric="cosine", include_self=False)
    knn = knn.maximum(knn.T).tocoo()
    edge_index_feat = torch.tensor(np.array([knn.row, knn.col]), dtype=torch.long)
    return x_aug, edge_index_feat


class DualGraphGNN(nn.Module):
    """创新点 B：原始拓扑图与特征 k-NN 图双通道门控融合"""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.topo_conv1 = GCNConv(in_dim, hidden_dim)
        self.feat_conv1 = GCNConv(in_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out_conv = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index_topo, edge_index_feat):
        x_drop = F.dropout(x, p=self.dropout, training=self.training)
        h_topo = F.relu(self.topo_conv1(x_drop, edge_index_topo))
        h_feat = F.relu(self.feat_conv1(x_drop, edge_index_feat))
        g = torch.sigmoid(self.gate(torch.cat([h_topo, h_feat], dim=-1)))
        h = g * h_topo + (1.0 - g) * h_feat
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out_conv(h, edge_index_topo)
