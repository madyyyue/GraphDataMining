import time
import torch
from torch_geometric.nn import CorrectAndSmooth
from torch_sparse import SparseTensor


def evaluate_probs(probs, y_true, split_idx, evaluator):
    y_pred = probs.argmax(dim=-1, keepdim=True)
    res = {}
    for split in ["train", "valid", "test"]:
        idx = split_idx[split]
        res[split] = evaluator.eval({"y_true": y_true[idx], "y_pred": y_pred[idx]})["acc"]
    return res


def build_normalized_adj(edge_index, num_nodes, device, add_self_loops=False):
    adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=(num_nodes, num_nodes))
    adj = adj.to_symmetric()
    if add_self_loops:
        adj = adj.set_diag()
    deg = adj.sum(dim=1).to(torch.float)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    adj = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
    return adj.to(device)


def apply_correct_and_smooth(
    probs,
    data,
    split_idx,
    evaluator,
    device,
    adj_norm=None,
    num_correction_layers=50,
    correction_alpha=1.0,
    num_smoothing_layers=50,
    smoothing_alpha=0.8,
    autoscale=False,
    scale=20.0,
):
    """创新点 C：Correct & Smooth 后处理（使用对称归一化邻接矩阵 D^{-1/2} A D^{-1/2}）"""
    t0 = time.time()
    if adj_norm is None:
        adj_norm = build_normalized_adj(data.edge_index, data.num_nodes, device)
    y_soft = probs.to(device)
    y_train = data.y[split_idx["train"]].to(device)
    train_idx = split_idx["train"].to(device)

    cs = CorrectAndSmooth(
        num_correction_layers=num_correction_layers,
        correction_alpha=correction_alpha,
        num_smoothing_layers=num_smoothing_layers,
        smoothing_alpha=smoothing_alpha,
        autoscale=autoscale,
        scale=scale,
    )
    y_soft = cs.correct(y_soft, y_train, train_idx, adj_norm)
    y_soft = cs.smooth(y_soft, y_train, train_idx, adj_norm)
    elapsed = time.time() - t0
    res = evaluate_probs(y_soft.cpu(), data.y, split_idx, evaluator)
    return res, elapsed
