import unittest

import torch

from src.exp_m32 import FUSIONS, M32, make_model, propagate, run


class M32Test(unittest.TestCase):
    def test_selected_powers(self):
        adj = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        x = torch.tensor([[1., 0.], [0., 3.]])
        output = dict(propagate(adj, x, M32))
        self.assertEqual(tuple(output), M32)
        for k, matrix in output.items():
            torch.testing.assert_close(matrix, torch.linalg.matrix_power(adj, k) @ x)

    def test_fusion(self):
        features = [torch.randn(4, 100) for _ in M32]
        for mode in FUSIONS:
            net = make_model(M32, mode).eval()
            logits, weights = net(features, return_weights=True)
            torch.testing.assert_close(net(features), logits)
            self.assertEqual(tuple(weights.shape), (4, 11))
            torch.testing.assert_close(weights.sum(1), torch.ones(4))
            self.assertEqual(net.hop_weights.requires_grad, mode in ("global", "node"))
            if mode == "mean":
                torch.testing.assert_close(weights, torch.full_like(weights, 1 / 11))
            if mode == "ppr":
                self.assertAlmostEqual(weights[0, 4].item(), .9**4 - .9**6)
                self.assertAlmostEqual(weights[0, -1].item(), .9**32)

    def test_small_cpu_run(self):
        torch.manual_seed(1)
        features = [torch.randn(24, 100) for _ in M32]
        degrees = torch.tensor([0, 5, 10, 20, 50, 100] * 4)
        meta = (torch.randint(47, (24, 1)), 12, 6, degrees)
        row = run(features, meta, M32, "node", 0, torch.device("cpu"))
        self.assertEqual([g["n"] for g in row["groups"]], [1] * 6)
        self.assertIn(row["epoch"], range(5, 31, 5))
