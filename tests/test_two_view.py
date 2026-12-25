import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sam2d3d.losses import projection_scl_loss


class TestTwoView(unittest.TestCase):
    def test_four_equal_embeddings(self):
        x = torch.ones(2, 3, 1, 1, 1)
        y = torch.tensor([0.2, 0.8]).view(2, 1, 1, 1, 1)
        stats = {}
        loss = projection_scl_loss(x, y, second_features=x, batch_stats=stats,
                                   foreground_bin_edges=torch.tensor([0.5]))
        self.assertTrue(stats["has_negatives"])
        self.assertAlmostEqual(loss.item(), math.log(3), places=5)

    def test_both_views_receive_gradients(self):
        x = torch.eye(2).view(2, 2, 1, 1, 1).requires_grad_()
        z = (x.detach() + 0.3).requires_grad_()
        y = torch.arange(2.).view(2, 1, 1, 1, 1)
        loss = projection_scl_loss(x, y, temperature=0.5, second_features=z)
        loss.backward()
        for view in (x, z):
            self.assertTrue(torch.isfinite(view.grad).all())
            self.assertGreater(view.grad.norm().item(), 0)

    def test_no_negatives(self):
        for n in (1, 2):
            x = torch.randn(n, 3, 1, 1, 1, requires_grad=True)
            y = torch.ones(n, 1, 1, 1, 1)
            stats = {}
            loss = projection_scl_loss(x, y, second_features=x, batch_stats=stats)
            self.assertFalse(stats["has_negatives"])
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertEqual(x.grad.norm().item(), 0)
