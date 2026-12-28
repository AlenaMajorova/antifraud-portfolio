"""Source-level tests; integration test runs when MLflow is installed."""
import importlib.util
import tempfile
import unittest
import os
from collections import Counter
from pathlib import Path

from src.log_experiments import ARTIFACTS, build_runs, history_points, import_runs, metrics_for


@unittest.skipUnless(os.environ.get("RUN_FULL_ARTIFACT_TESTS") == "1",
                     "Requires the complete non-public project artifacts")
class ImportPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = build_runs()

    def test_experiments_and_unique_runs(self):
        counts = Counter(run.experiment for run in self.runs)
        self.assertEqual(len(counts), 6)
        self.assertEqual(len(self.runs), 152)
        self.assertEqual(len({(r.experiment, r.name) for r in self.runs}), 152)
        self.assertEqual(len({r.identity(ARTIFACTS) for r in self.runs}), 152)

    def test_seed_runs_keep_all_periods_separate(self):
        repeats = [r for r in self.runs if r.tags["run_kind"] == "seed_run"]
        self.assertEqual(len(repeats), 78)
        for run in repeats:
            self.assertIn(run.params["seed"], (42, 123, 2026))
            for split in ("val", "test", "test_1", "test_2", "test_3"):
                self.assertIn(f"{split}_average_precision", run.metrics)
                self.assertIn(f"{split}_fraud_detected", run.metrics)
            self.assertEqual(run.metrics["test_review_count"], 885)
            self.assertEqual(run.metrics["test_fraud_detected"] +
                             run.metrics["test_false_positives"], 885)

    def test_summary_of_two_boosters(self):
        run = next(r for r in self.runs if r.name == "seed_stability | Два бустинга")
        self.assertEqual(run.params["n_seeds"], 3)
        self.assertAlmostEqual(run.metrics["test_average_precision_mean"], 0.566561, places=6)
        self.assertEqual(run.metrics["test_fraud_detected_mean"], 808)
        self.assertNotIn("seed", run.params)
        self.assertNotIn("test_average_precision", run.metrics)

    def test_count_derivation_and_invalid_input(self):
        metrics = metrics_for({"Precision@1%": str(797 / 885), "Review Count": "885"}, "test")
        self.assertEqual(metrics["test_fraud_detected"], 797)
        self.assertEqual(metrics["test_false_positives"], 88)
        with self.assertRaises(ValueError):
            metrics_for({"reviews": "885", "hits": "797", "false_positives": "1",
                         "precision": str(797 / 885)}, "test")

    def test_histories_use_separate_metric_names_and_valid_steps(self):
        for run in self.runs:
            if run.history:
                points = list(history_points(ARTIFACTS, run.history))
                self.assertTrue(points, run.history)
                self.assertTrue(all(key.startswith("history_") and step >= 0
                                    for key, _, step in points))

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "MLflow not installed")
    def test_real_tracking_store_idempotence(self):
        from mlflow import MlflowClient

        run = next(r for r in self.runs if r.name == "CatBoost | seed=42")
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            uri = f"sqlite:///{root / 'mlflow.db'}"
            self.assertEqual(import_runs([run], uri, artifact_location=root / "artifacts"), (1, 0))
            self.assertEqual(import_runs([run], uri, artifact_location=root / "artifacts"), (0, 1))
            client = MlflowClient(tracking_uri=uri)
            exp = client.get_experiment_by_name(run.experiment)
            records = client.search_runs([exp.experiment_id])
            self.assertEqual(len(records), 1)
            saved = records[0]
            self.assertEqual(saved.info.status, "FINISHED")
            self.assertEqual(saved.data.metrics["test_fraud_detected"],
                             run.metrics["test_fraud_detected"])
            self.assertTrue(client.list_artifacts(saved.info.run_id, "provenance"))


if __name__ == "__main__":
    unittest.main()
