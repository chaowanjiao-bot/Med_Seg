import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from sam2d3d.utils.metric_summary import describe
from evaluate_predictions import surface_distances_mm


class SummaryTests(unittest.TestCase):
    def test_unequal_folds_and_case_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"run_dir": tmp}))
            for fold, values in enumerate([[0, 0], [1]]):
                path = root / f"fold_{fold}/predictions_test/metrics/per_case_metrics.csv"
                path.parent.mkdir(parents=True)
                path.write_text("case_id,dice,hd95_mm\n" + "".join(
                    f"{fold}_{i},{x},{'inf' if x == 0 else 2}\n" for i, x in enumerate(values)))

            def run(*args):
                subprocess.check_output([sys.executable, str(ROOT / "scripts/summarize_cv_metrics.py"),
                                         "--config", str(cfg), "--num-folds", "2", *args])
                return json.loads((root / "cv_summary/test_summary.json").read_text())

            result = run()
            self.assertEqual(result["unit"], "fold")
            self.assertEqual(result["mean"]["dice"], 0.5)
            self.assertAlmostEqual(result["std"]["dice"], 0.5 ** 0.5)
            self.assertEqual(result["valid_n"]["hd95_mm"], 1)
            self.assertIsNone(result["std"]["hd95_mm"])
            pooled = run("--unit", "case", "--ddof", "0")
            self.assertAlmostEqual(pooled["mean"]["dice"], 1/3)
            self.assertAlmostEqual(pooled["std"]["dice"], np.std([0, 0, 1]))

    def test_empty_prediction(self):
        mask = np.ones((2, 2, 2))
        hd, asd = surface_distances_mm(mask * 0, mask, (1, 1, 1))
        self.assertTrue(np.isnan(hd) and np.isnan(asd))
        row = {"dice": 0, "asd_mm": asd}
        result = describe([row], row.keys())
        self.assertEqual(result["mean"]["dice"], 0)
        self.assertIsNone(result["mean"]["asd_mm"])
        self.assertIsNone(result["std"]["dice"])

    def test_table_three_rounded_fold_means(self):
        values = [74.53, 68.67, 72.28, 75.89, 70.03]
        result = describe([{"dice": x} for x in values], ["dice"])
        self.assertAlmostEqual(result["mean"]["dice"], 72.28)
        self.assertEqual(round(result["std"]["dice"], 2), 3.01)
