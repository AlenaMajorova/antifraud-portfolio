"""Contract tests without requiring a running registry or real transaction data."""
import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api import MAX_BATCH, Runtime, SCORE_COLUMNS, create_app


class FakeModel:
    def predict(self, frame):
        self.last_frame = frame
        return pd.DataFrame([[0.2, 0.4, 0.3]] * len(frame), columns=SCORE_COLUMNS)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.runtime = Runtime(self.model, "7", {"num": "double", "cat": "string", "id": "double"},
                               frozenset({"id"}))
        self.context = TestClient(create_app(lambda: self.runtime))
        self.client = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    @staticmethod
    def row(transaction_id=1, **features):
        return {"transaction_id": transaction_id, "features": {
            "num": 2.0, "cat": "x", "id": 42, **features,
        }}

    def send(self, *rows):
        return self.client.post("/predict", json={"transactions": list(rows)})

    def test_health_and_readiness(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/ready").json()["model_version"], "7")

    def test_local_demo_no_cdn(self):
        response = self.client.get("/demo")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("POST /predict", response.text)
        self.assertNotIn('<script src=', response.text)
        self.assertNotIn('cdn.jsdelivr', response.text)

    def test_schema_example_is_executable(self):
        schema = self.client.get("/schema").json()
        self.assertEqual([x["name"] for x in schema["features"]], ["num", "cat", "id"])
        self.assertTrue(schema["features"][-1]["integer_only"])
        self.assertEqual(self.client.post("/predict", json=schema["example_request"]).status_code, 200)

    def test_batch_order_and_model_version(self):
        result = self.send(self.row(4), self.row(2)).json()
        self.assertEqual(result["model_version"], "7")
        self.assertEqual([x["transaction_id"] for x in result["predictions"]], [4, 2])
        self.assertEqual(result["predictions"][0]["risk_score"], 0.3)

    def test_nulls_and_order(self):
        response = self.send({"transaction_id": 1, "features": {"id": None, "cat": None, "num": None}})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(list(self.model.last_frame.columns), ["num", "cat", "id"])
        self.assertTrue(self.model.last_frame.isna().all().all())
        self.assertEqual(str(self.model.last_frame.num.dtype), "float64")
        self.assertEqual(str(self.model.last_frame.cat.dtype), "object")

    def test_missing_and_extra_features(self):
        row = self.row()
        del row["features"]["num"]
        row["features"]["isFraud"] = 1
        response = self.send(row)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"]["missing"], ["num"])
        self.assertEqual(response.json()["detail"]["extra"], ["isFraud"])

    def test_invalid_types_and_ranges(self):
        for row in (self.row(num="2"), self.row(cat=1), self.row(num=True),
                    self.row(num=1e100), self.row(id=12.5), self.row(id=2**54),
                    self.row(transaction_id="1"), self.row(transaction_id=0)):
            with self.subTest(row=row):
                self.assertEqual(self.send(row).status_code, 422)
        raw = '{"transactions":[{"transaction_id":1,"features":{"num":NaN,"cat":"x","id":42}}]}'
        self.assertEqual(self.client.post("/predict", content=raw,
                                        headers={"Content-Type": "application/json"}).status_code, 422)

    def test_request_size_and_unique_ids(self):
        self.assertEqual(self.send().status_code, 422)
        self.assertEqual(self.send(self.row(1), self.row(1)).status_code, 422)
        self.assertEqual(self.send(*(self.row(i+1) for i in range(MAX_BATCH+1))).status_code, 422)

    def test_extra_envelope_fields(self):
        self.assertEqual(self.client.post("/predict", json={
            "transactions": [self.row()], "unexpected": True,
        }).status_code, 422)

    def test_model_error_is_not_exposed(self):
        def fail(frame):
            raise RuntimeError("private internal error")
        self.model.predict = fail
        response = self.send(self.row())
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Inference failed"})

    def test_invalid_model_results(self):
        self.model.predict = lambda frame: pd.DataFrame([[0, 0, np.nan]], columns=SCORE_COLUMNS)
        self.assertEqual(self.send(self.row()).status_code, 500)


if __name__ == "__main__":
    unittest.main()
