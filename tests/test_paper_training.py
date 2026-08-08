import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sam2d3d.data.dataset import _maybe_elastic_deform_many, _maybe_rotate_degrees_many
from sam2d3d.losses import projection_scl_loss, unlabeled_consistency_loss


class PaperTrainingTests(unittest.TestCase):
    def test_paper_config_matches_manuscript(self):
        config = json.loads((ROOT / "configs" / "paper_sam2d3d_pfn.json").read_text())
        self.assertEqual(config["model_version"], "v1")
        self.assertEqual(config["train_patch_size"], [32, 128, 128])
        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["epochs"], 300)
        self.assertEqual(config["optimizer"], "adamw")
        self.assertFalse(config["mobile_sam_trainable"])
        self.assertEqual(config["mobile_sam_input_size"], 1024)
        self.assertEqual(config["lambda_consistency"], 0.5)
        self.assertEqual(config["lambda_scl"], 0.1)
        self.assertEqual(config["lambda_perturbation"], 0.3)

    def test_decile_contrastive_loss_is_finite_and_differentiable(self):
        features = torch.randn(4, 8, 2, 2, 2, requires_grad=True)
        targets = torch.zeros(4, 1, 2, 2, 2)
        targets[1, :, 0] = 1
        targets[2, :, :1] = 1
        targets[3] = 1
        edges = torch.tensor([0.1, 0.3, 0.7])
        loss = projection_scl_loss(features, targets, temperature=0.07, foreground_bin_edges=edges)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(features.grad)

    def test_labelled_perturbation_loss_is_finite(self):
        logits = torch.randn(2, 1, 4, 4, 4)
        noisy_logits = logits + 0.1 * torch.randn_like(logits)
        self.assertTrue(torch.isfinite(unlabeled_consistency_loss(logits, noisy_logits)))

    def test_geometric_augmentations_preserve_shape_and_binary_label(self):
        image = np.random.randn(16, 16, 8).astype(np.float32)
        label = np.zeros_like(image)
        label[4:12, 4:12, 2:6] = 1
        rotated = _maybe_rotate_degrees_many([image, label], p=1.0, max_degrees=15.0)
        deformed = _maybe_elastic_deform_many(rotated, p=1.0, alpha=2.0, sigma=1.0)
        self.assertEqual(deformed[0].shape, image.shape)
        self.assertEqual(deformed[1].shape, label.shape)
        self.assertTrue(set(np.unique(deformed[1])).issubset({0.0, 1.0}))


if __name__ == "__main__":
    unittest.main()
