"""ogbn-products: offline multi-scale propagation and mini-batch classification."""
import argparse
import copy
import json
import os
from pathlib import Path
import tempfile
import time

import torch
import torch.nn.functional as F
from ogb.nodeproppred import Evaluator, PygNodePropPredDataset

from models.ppr_gnn import build_sym_adj, DecoupledAdaptivePPR

M32 = (0, 1, 2, 3, 4, 6, 8, 10, 16, 24, 32)
K10 = tuple(range(11))
FUSIONS = ("node", "global", "mean", "ppr")


@torch.no_grad()
def propagate(adj, x, hops):
    """Yield raw features. Row normalization must not affect the recurrence."""
    for k in range(hops[-1] + 1):
        if k in hops:
            yield k, x
        if k < hops[-1]:
            x = adj @ x


def prepare(root, cache, hops, device):
    ds = PygNodePropPredDataset(name="ogbn-products", root=str(root))
    graph, split = ds[0], ds.get_idx_split()
    order = torch.cat([split[key] for key in ("train", "valid", "test")])
    adj = build_sym_adj(graph.edge_index, graph.num_nodes)
    degrees = adj.storage.rowcount()[order] - 1
    idx = order.to(device)
    csr = adj.to_torch_sparse_csr_tensor().to(device)
    for k, h in propagate(csr, graph.x.to(device), hops):
        torch.save(h[idx].cpu(), cache / f"{k}.pt")
    return graph.y[order], len(split["train"]), len(split["valid"]), degrees


def make_model(hops, fusion):
    # Match the original RNG sequence for paired seeds, including the classifier.
    net = DecoupledAdaptivePPR(100, 256, 47, K=len(hops) - 1, node_gate=True)
    if fusion != "node":
        net.node_gate = False
        del net.gate_lin
    # Assign the geometric mass up to the next retained hop to the current one.
    tail = [0.9 ** k for k in hops] + [0.]
    mass = torch.tensor([a - b for a, b in zip(tail, tail[1:])])
    with torch.no_grad():
        if fusion == "mean":
            net.hop_weights.zero_()
        elif fusion == "ppr":
            net.hop_weights.copy_(mass.log())
        elif hops != K10:
            net.hop_weights.copy_(mass)
    net.hop_weights.requires_grad_(fusion in ("node", "global"))
    return net


def run(features, metadata, hops, fusion, seed, device, l2=True):
    y, n, v, degrees = metadata
    evaluator = Evaluator(name="ogbn-products")

    def load(start, end):
        def read(f):
            x = f[start:end].to(device)
            return F.normalize(x, dim=-1) if l2 else x
        return [read(f) for f in features]

    def accuracy(labels, predictions):
        return 100 * evaluator.eval({"y_true": labels, "y_pred": predictions[:, None]})["acc"]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    train, valid = load(0, n), load(n, n + v)
    labels = y[:n, 0].to(device)
    torch.manual_seed(seed)
    net = make_model(hops, fusion).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    best, times = -1, []
    for epoch in range(1, 31):
        net.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for ids in torch.randperm(n, device=device).split(1024):
            optimizer.zero_grad()
            loss = F.cross_entropy(net([x[ids] for x in train]), labels[ids])
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if epoch % 5 == 0:
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net([x[i:i+8192] for x in valid]).argmax(1).cpu()
                                  for i in range(0, v, 8192)])
            score = accuracy(y[n:n+v], pred)
            if score > best:
                best, chosen, state = score, epoch, copy.deepcopy(net.state_dict())

    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    net.load_state_dict(state)
    net.eval()
    predictions, attention = [], []
    with torch.no_grad():
        for i in range(n + v, len(y), 16384):
            logits, weights = net(load(i, i + 16384), return_weights=True)
            predictions.append(logits.argmax(1).cpu())
            attention.append(weights.cpu())
    pred, weights = torch.cat(predictions), torch.cat(attention)
    correct = pred == y[n+v:, 0]
    groups = []
    bins = torch.bucketize(degrees[n+v:], torch.tensor([5, 10, 20, 50, 100]), right=True)
    for group in range(6):
        mask = bins == group
        if mask.any():
            groups.append(dict(group=group, n=int(mask.sum()), correct=int(correct[mask].sum()),
                               weights=weights[mask].mean(0).tolist()))
    return dict(seed=seed, hops=hops, fusion=fusion, l2=l2, epoch=chosen, val=best,
                test=accuracy(y[n+v:], pred), sec=sum(times)/len(times),
                peak_gib=peak, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=os.getenv("OGB_DATA_ROOT", "data"))
    parser.add_argument("--cache-dir", type=Path, help="Parent for temporary FP32 files")
    parser.add_argument("--out", type=Path, default=Path("results/m32"))
    parser.add_argument("--scale", choices=["m32", "k10"], default="m32")
    parser.add_argument("--fusion", choices=FUSIONS, nargs="+", default=["node"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--no-l2", action="store_true")
    args = parser.parse_args()
    hops = M32 if args.scale == "m32" else K10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.cache_dir) as folder:
        metadata = prepare(args.data_root, Path(folder), hops, device)
        features = [torch.load(Path(folder) / f"{k}.pt", mmap=True, weights_only=True)
                    for k in hops]
        for seed in args.seeds:
            for fusion in args.fusion:
                result = run(features, metadata, hops, fusion, seed, device, not args.no_l2)
                norm = "raw" if args.no_l2 else "l2"
                path = args.out / f"{args.scale}_{norm}_{fusion}_{seed}.json"
                path.write_text(json.dumps(result, indent=2) + "\n")
                print(path, result["val"], result["test"], flush=True)
        del features


if __name__ == "__main__":
    main()
