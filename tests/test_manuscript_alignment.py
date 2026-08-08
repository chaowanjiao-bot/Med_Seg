import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sam2d3d.models.factory import build_model_from_config

spec = importlib.util.spec_from_file_location("evaluation", ROOT / "scripts" / "evaluate_predictions.py")
evaluation = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluation)

class ManuscriptAlignmentTests(unittest.TestCase):
    def config(self):
        c=json.loads((ROOT/"configs"/"paper_sam2d3d_pfn.json").read_text())
        c.update(use_mobile_sam=False, feature_dim=8, require_mobile_sam_checkpoint=False)
        return c
    def test_transformer_and_modules(self):
        model=build_model_from_config(self.config())
        self.assertEqual(len(model.transformer.encoder.layers),4)
        self.assertEqual(model.transformer.encoder.layers[0].self_attn.num_heads,8)
        self.assertEqual(model.transformer.positional_encoding.shape, (1,256,4,8,8))
        self.assertTrue(hasattr(model,"pfm") and hasattr(model,"da1") and hasattr(model,"msc"))
    def test_forward_shape(self):
        model=build_model_from_config(self.config()).eval()
        with torch.no_grad(): out=model(torch.randn(1,1,8,32,32))
        self.assertEqual(out["logits"].shape,(1,1,8,32,32))
    def test_physical_surface_metrics(self):
        a=np.zeros((7,7,7),dtype=np.uint8); b=a.copy(); a[2:5,2:5,2:5]=1; b[3:6,2:5,2:5]=1
        hd95,asd=evaluation.surface_distances_mm(a,b,(2.0,1.0,1.0))
        self.assertGreater(hd95,0); self.assertGreater(asd,0)

if __name__ == "__main__": unittest.main()
