import unittest
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.ensemble import FraudEnsemble, select_review_queue, signature_dataframe

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@unittest.skipUnless(os.environ.get("RUN_FULL_ARTIFACT_TESTS") == "1",
                     "Requires the complete non-public project artifacts")
class TestEnsemble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = FraudEnsemble(ARTIFACTS / "02-tabular_baseline/baseline_config.json",
                                  ARTIFACTS / "02-tabular_baseline/lightgbm.txt",
                                  ARTIFACTS / "publication/repeats/cat_42.cbm", threads=2)
        cls.lgb = pd.read_parquet(ARTIFACTS / "повторная_оценка/тест/all_test_predictions.parquet",
                                  columns=["TransactionID", "LightGBM"]).set_index("TransactionID")
        cls.cat = pd.read_parquet(ARTIFACTS / "publication/repeats/cat_42.parquet").set_index("TransactionID")
        cls.ids = cls.lgb.index[:12].tolist()
        cls.inputs = pd.read_parquet(ARTIFACTS / "01-eda/transactions.parquet",
                                     columns=cls.model.features + ["TransactionID"],
                                     filters=[("TransactionID", "in", cls.ids)]).set_index("TransactionID").loc[cls.ids]

    def test_matches_saved_scores(self):
        got = self.model.predict(self.inputs)
        np.testing.assert_allclose(got.lightgbm_score, self.lgb.loc[self.ids, "LightGBM"], atol=2e-5, rtol=0)
        np.testing.assert_allclose(got.catboost_score, self.cat.loc[self.ids, "score"], atol=2e-5, rtol=0)
        np.testing.assert_allclose(got.risk_score,
                                   0.5 * got.lightgbm_score + 0.5 * got.catboost_score)

    def test_contract_and_order(self):
        frame = signature_dataframe(self.inputs, self.model.config)
        expected = self.model.predict(self.inputs)
        np.testing.assert_allclose(self.model.predict(frame[frame.columns[::-1]]), expected,
                                   atol=2e-5, rtol=0)
        np.testing.assert_allclose(self.model.predict(frame.iloc[:1]), expected.iloc[:1],
                                   atol=2e-5, rtol=0)

    def test_rejects_bad_schema(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.model.predict(self.inputs.drop(columns=self.model.features[0]))
        with self.assertRaisesRegex(ValueError, "extra"):
            self.model.predict(self.inputs.assign(isFraud=1))

    def test_unknown_and_missing_categories(self):
        frame = self.inputs.iloc[:1].copy()
        frame["ProductCD"] = "__UNSEEN__"
        frame["card1"] = np.nan
        frame["TransactionAmt"] = np.nan
        self.assertTrue(np.isfinite(self.model.predict(frame).to_numpy()).all())

    def test_budget_and_tie_breaking(self):
        ids = [9, 2, 1, 8, 4]
        scores = [0.9, 0.9, 0.1, 0.9, 0.4]
        np.testing.assert_array_equal(select_review_queue(ids, scores, 0.4), [1, 3])
        self.assertEqual(len(select_review_queue(ids, scores)), 0)
        with self.assertRaises(ValueError):
            select_review_queue([1, 1], [0.1, 0.2], 0.5)


if __name__ == "__main__":
    unittest.main()
