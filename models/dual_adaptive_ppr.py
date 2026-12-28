"""Weighted semantic kNN and dual propagation for small citation graphs."""

import torch
import torch.nn.functional as F

from .ppr_gnn import AdaptivePPRGNN


@torch.no_grad()
def semantic_graph(x, k=10):
    """Dense O(N²) construction for Cora/CiteSeer. Symmetrize AFTER row selection."""
    if k < 1:
        raise ValueError("k must be positive")
    u = F.normalize(x)
    sim = (u @ u.T).clamp_min_(0)
    sim.fill_diagonal_(0)
    idx = sim.argsort(dim=1, descending=True, stable=True)[:, :k]
    weights = torch.zeros_like(sim).scatter_(1, idx, sim.gather(1, idx))
    return torch.maximum(weights, weights.T)


def normalize_graph(weights):
    """Add self-loops and normalize by weighted degree."""
    adj = weights.clone()
    adj.fill_diagonal_(1)
    d = adj.sum(1).rsqrt()
    return (d[:, None] * adj * d[None, :]).to_sparse_csr()


def propagate(adj, h):
    # One shared graph, independent feature columns for each initialization.
    batch, n, c = h.shape
    flat = h.transpose(0, 1).reshape(n, batch * c)
    return torch.sparse.mm(adj, flat).view(n, batch, c).transpose(0, 1)


def fuse_hops(h, citation, semantic, beta, gamma, dropout, training):
    """h: [runs, nodes, classes], gamma: [runs, K+1]. Inputs are normalized."""
    if not 0 <= beta <= 1 or (beta and semantic is None):
        raise ValueError("Use beta in [0,1] and supply a semantic graph if beta > 0")
    cite = sem = h
    features = [h]
    for _ in range(gamma.size(1) - 1):
        cite = propagate(citation, cite)
        if beta:
            sem = propagate(semantic, sem)
            features.append((1 - beta) * cite + beta * sem)
        else:
            features.append(cite)
    hops = torch.stack(features, 1)
    if training:
        # Keep the recurrence and the zero-hop scores free of propagation dropout.
        hops = torch.stack([hops[:, 0]] + [
            F.dropout(t, dropout, True) for t in hops.unbind(1)[1:]
        ], 1)
    return (hops * gamma[:, :, None, None]).sum(1)


class DualGraphAdaptivePPRGNN(AdaptivePPRGNN):
    """Same trainable parameters as AdaptivePPRGNN. Pass normalized sparse matrices."""

    def forward(self, x, citation, semantic=None, beta=0.0):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        h = self.lin2(F.dropout(x, self.dropout, self.training))
        return fuse_hops(h[None], citation, semantic, beta, self.hop_weights[None],
                         self.prop_dropout, self.training)[0]
