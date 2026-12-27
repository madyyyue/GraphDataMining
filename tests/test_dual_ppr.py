import unittest

import torch

from models.dual_adaptive_ppr import (
    DualGraphAdaptivePPRGNN, fuse_hops, normalize_graph, semantic_graph,
)
from models.ppr_gnn import AdaptivePPRGNN


class DualPPRTest(unittest.TestCase):
    def test_weighted_union(self):
        x = torch.tensor([[1., 0.], [3., 4.], [0., 1.], [0., 0.]])
        adj = semantic_graph(x, 1)
        expected = torch.tensor([[0., .6, 0., 0.], [.6, 0., .8, 0.],
                                 [0., .8, 0., 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(adj, expected)
        self.assertEqual(normalize_graph(adj).to_dense()[3, 3].item(), 1.)

    def test_beta_zero_matches_original(self):
        a = torch.tensor([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
        x = torch.eye(3)
        ref = AdaptivePPRGNN(3, 4, 2).eval()
        model = DualGraphAdaptivePPRGNN(3, 4, 2).eval()
        model.load_state_dict(ref.state_dict())
        torch.testing.assert_close(model(x, normalize_graph(a)), ref(x, a.nonzero().T))

    def test_no_cross_graph_walks(self):
        a = normalize_graph(torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]))
        b = normalize_graph(torch.tensor([[0., 0., 0.], [0., 0., 1.], [0., 1., 0.]]))
        h = torch.eye(3)
        gamma = torch.tensor([[.2, .3, .5]])
        out = fuse_hops(h[None], a, b, .25, gamma, 0., False)
        expected = sum(gamma[0, k] * (.75 * a.to_dense().matrix_power(k) +
                                       .25 * b.to_dense().matrix_power(k)) for k in range(3))
        torch.testing.assert_close(out[0], expected)
        self.assertEqual(out[0, 0, 2].item(), 0.)


if __name__ == '__main__':
    unittest.main()
