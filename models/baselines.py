import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=3, dropout=0.5, use_bn=True):
        super().__init__()
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList() if use_bn else None
        if num_layers == 1:
            self.lins.append(nn.Linear(in_dim, out_dim))
        else:
            self.lins.append(nn.Linear(in_dim, hidden_dim))
            if use_bn:
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            for _ in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    self.bns.append(nn.BatchNorm1d(hidden_dim))
            self.lins.append(nn.Linear(hidden_dim, out_dim))
        self.dropout = dropout
        self.use_bn = use_bn

    def forward(self, x, edge_index=None):
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lins[-1](x)


class GCN(nn.Module):
    """小图(Cora/Citeseer)请设 use_bn=False；大图全图模式请传预归一化 SparseTensor 并设 normalize=False"""

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5, use_bn=False, cached=False, normalize=True):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList() if use_bn else None
        if num_layers == 1:
            self.convs.append(GCNConv(in_dim, out_dim, cached=cached, normalize=normalize))
        else:
            self.convs.append(GCNConv(in_dim, hidden_dim, cached=cached, normalize=normalize))
            if use_bn:
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_dim, hidden_dim, cached=cached, normalize=normalize))
                if use_bn:
                    self.bns.append(nn.BatchNorm1d(hidden_dim))
            self.convs.append(GCNConv(hidden_dim, out_dim, cached=cached, normalize=normalize))
        self.dropout = dropout
        self.use_bn = use_bn

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=3, dropout=0.5, use_bn=True):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList() if use_bn else None
        if num_layers == 1:
            self.convs.append(SAGEConv(in_dim, out_dim))
        else:
            self.convs.append(SAGEConv(in_dim, hidden_dim))
            if use_bn:
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim))
                if use_bn:
                    self.bns.append(nn.BatchNorm1d(hidden_dim))
            self.convs.append(SAGEConv(hidden_dim, out_dim))
        self.dropout = dropout
        self.use_bn = use_bn

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader, device):
        """OGB 官方推荐的逐层全邻居推理，显存可控且精度无损"""
        self.eval()
        for i, conv in enumerate(self.convs):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id].to(device)
                edge_index = batch.edge_index.to(device)
                x = conv(x, edge_index)[: batch.batch_size]
                if i < len(self.convs) - 1:
                    if self.use_bn:
                        x = self.bns[i](x)
                    x = F.relu(x)
                xs.append(x.cpu())
            x_all = torch.cat(xs, dim=0)
        return x_all


class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=8, dropout=0.6):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)
