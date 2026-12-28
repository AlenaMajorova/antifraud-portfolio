import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ensemble import select_review_queue
from src.import_public_history import load_history, import_history


class TestPublicHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = load_history()

    def test_run_counts(self):
        self.assertEqual(len(self.runs), 152)
        self.assertEqual(len({run["experiment"] for run in self.runs}), 6)

    def test_model_summary(self):
        run = next(x for x in self.runs if x["name"] == "seed_stability | Два бустинга")
        self.assertAlmostEqual(run["metrics"]["test_average_precision_mean"], 0.566561, places=6)
        self.assertEqual(run["metrics"]["test_fraud_detected_mean"], 808)

    def test_no_individual_records(self):
        for run in self.runs:
            self.assertNotIn("source_rows", run)
            self.assertNotIn("files", run)
            self.assertNotIn("last_id", run["metrics"])

    def test_rank_ties_and_budget(self):
        result = select_review_queue([4, 3, 1, 2], [0.6, 0.8, 0.8, 0.1], 0.5)
        np.testing.assert_array_equal(result, [2, 1])

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow not installed")
    def test_idempotent_public_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            uri=f"sqlite:///{path / 'db.sqlite'}"
            root=path/'artifacts'
            root.mkdir()
            self.assertEqual(import_history(self.runs[:1],uri,root), (1,0))
            self.assertEqual(import_history(self.runs[:1],uri,root), (0,1))


if __name__ == "__main__":
    unittest.main()
