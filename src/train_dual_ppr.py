"""Run from the repository root: python -m src.train_dual_ppr --dataset Cora."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from torch import nn
from torch.nn import functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from models.dual_adaptive_ppr import (
    DualGraphAdaptivePPRGNN, fuse_hops, normalize_graph, semantic_graph,
)


def fit(data, classes, citation, semantic, beta, seeds, epochs):
    # Stack independent MLPs to share sparse matrix multiplies across seeds.
    models = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        models.append(DualGraphAdaptivePPRGNN(data.num_features, 64, classes, K=10))

    def pack(get):
        return nn.Parameter(torch.stack([get(m).detach() for m in models]).to(data.x.device))

    w1, b1 = pack(lambda m: m.lin1.weight.T), pack(lambda m: m.lin1.bias[None])
    w2, b2 = pack(lambda m: m.lin2.weight.T), pack(lambda m: m.lin2.bias[None])
    gamma = pack(lambda m: m.hop_weights)
    opt = torch.optim.Adam([
        dict(params=[w1, b1, w2, b2], weight_decay=5e-4),
        dict(params=[gamma], weight_decay=0),
    ], lr=0.01)
    x = data.x.expand(seeds, -1, -1)

    def forward(train):
        h = F.dropout(x, 0.5, train).bmm(w1) + b1
        h = F.dropout(h.relu(), 0.5, train).bmm(w2) + b2
        return fuse_hops(h, citation, semantic, beta, gamma, 0.2, train)

    torch.manual_seed(202612)
    best = x.new_full((seeds,), -1)
    pred = data.y.new_zeros(seeds, data.num_nodes)
    chosen = torch.zeros_like(best, dtype=torch.long)
    targets = data.y[data.train_mask].repeat(seeds)
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        scores = forward(True)[:, data.train_mask].reshape(-1, classes)
        (F.cross_entropy(scores, targets) * seeds).backward()
        opt.step()
        with torch.no_grad():
            y = forward(False).argmax(-1)
            val = (y[:, data.val_mask] == data.y[data.val_mask]).float().mean(1) * 100
            pred = torch.where((val > best)[:, None], y, pred)
            chosen = torch.where(val > best, epoch, chosen)
            best = torch.maximum(val, best)
    return pred, best.tolist(), chosen.tolist()


def groups(data, adj):
    # Freeze subgroups on the original graph, before any semantic edges.
    low = adj.sum(1) <= 1
    ids = connected_components(adj.cpu().numpy(), directed=False)[1]
    ids = torch.tensor(ids, device=adj.device)
    miss = ~torch.isin(ids, ids[data.train_mask])
    test = data.test_mask
    return dict(all=test, low=test & low, high=test & ~low, miss=test & miss,
                reach=test & ~miss, both=test & miss & low,
                miss_high=test & miss & ~low, low_reach=test & low & ~miss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['Cora', 'CiteSeer'], required=True)
    parser.add_argument('--data-root', default=os.getenv('OGB_DATA_ROOT', 'data'))
    parser.add_argument('--out', type=Path, default=Path('runs/dual_ppr'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--seeds', type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.seeds < 2:
        parser.error('Require at least one epoch and two seeds for sample SD.')
    ds = Planetoid(args.data_root, args.dataset, split='public', transform=NormalizeFeatures())
    data = ds[0].to(args.device)
    n = data.num_nodes
    idx, vals = gcn_norm(data.edge_index, num_nodes=n, add_self_loops=True)
    citation = torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce().to_sparse_csr()
    adj = data.x.new_zeros(n, n)
    adj[data.edge_index[0], data.edge_index[1]] = 1
    trials = []
    selected = {}
    for k in (0, 3, 10):
        sem = normalize_graph(semantic_graph(data.x, k)) if k else None
        mode = 'dual' if k else 'base'
        for beta in ([0.25, 0.5] if k else [0.0]):
            pred, val, epochs = fit(data, ds.num_classes, citation, sem, beta,
                                    args.seeds, args.epochs)
            record = dict(mode=mode, k=k, beta=beta, val=val, epochs=epochs)
            trials.append(record)
            print(args.dataset, mode, k, beta, 'validation', np.mean(val), flush=True)
            if mode not in selected or np.mean(val) > np.mean(selected[mode][0]['val']):
                selected[mode] = record, pred

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{args.dataset}_validation.json').write_text(json.dumps(trials, indent=2))
    rows = []
    for group, mask in groups(data, adj).items():
        for mode, (record, pred) in selected.items():
            acc = (pred[:, mask] == data.y[mask]).double().mean(1).cpu().numpy() * 100
            if mode == 'base':
                base = acc
            rows.append(dict(dataset=args.dataset, group=group, n=int(mask.sum()), method=mode,
                             k=record['k'], beta=record['beta'], mean=acc.mean(),
                             sd=acc.std(ddof=1), delta=(acc - base).mean(),
                             wins=int((acc > base).sum()), ties=int((acc == base).sum()),
                             **{f'seed{i}': v for i, v in enumerate(acc)}))
    with (args.out / f'{args.dataset}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
