"""Pure inference for the fixed-seed LightGBM + CatBoost ensemble.

Inputs are the 432 already prepared IEEE-CIS features, not raw transaction
and identity tables. No fitting or access to training data occurs in predict.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class FraudEnsemble:
    def __init__(self, config_path: str | Path, lightgbm_path: str | Path,
                 catboost_path: str | Path, threads: int = 4):
        # Lazy imports also allow building a model signature without loading weights.
        import lightgbm as lgb
        from catboost import CatBoostClassifier

        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.features = self.config["feature_cols"]
        self.cat_cols = self.config["cat_cols"]
        self.num_cols = self.config["num_cols"]
        self.categories = self.config["lightgbm"]["categories"]
        self.missing_category = self.config["catboost"]["missing_category"]
        self.weights = self.config["ensemble"]
        self.threads = threads
        if set(self.cat_cols) & set(self.num_cols) or set(self.features) != set(self.cat_cols + self.num_cols):
            raise ValueError("Feature partitions do not match the saved configuration")
        if len(self.features) != len(set(self.features)):
            raise ValueError("Duplicate feature names in configuration")
        if (set(self.weights) != {"lightgbm_weight", "catboost_weight"}
                or min(self.weights.values()) < 0 or not np.isclose(sum(self.weights.values()), 1)):
            raise ValueError("Ensemble weights must be nonnegative and sum to one")
        self.lightgbm = lgb.Booster(model_file=str(lightgbm_path))
        self.catboost = CatBoostClassifier()
        self.catboost.load_model(str(catboost_path))
        if self.lightgbm.feature_name() != self.features or self.catboost.feature_names_ != self.features:
            raise ValueError("Model feature order does not match the saved configuration")
        if self.lightgbm.pandas_categorical != [self.categories[c] for c in self.features if c in self.cat_cols]:
            raise ValueError("LightGBM categories do not match the saved configuration")
        if self.catboost.get_cat_feature_indices() != [i for i, c in enumerate(self.features) if c in self.cat_cols]:
            raise ValueError("CatBoost categorical indices do not match the saved configuration")

    def _normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame of prepared features")
        if frame.columns.has_duplicates:
            raise ValueError("Input has duplicate column names")
        missing = sorted(set(self.features) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(self.features))
        if missing or extra:
            raise ValueError(f"Unexpected feature schema: missing={missing}, extra={extra}")
        if frame.empty:
            raise ValueError("At least one transaction is required")
        out = frame.loc[:, self.features].copy()
        for col in self.num_cols:
            # Preserve missing values. Reject malformed values and infinities rather
            # than silently converting them into missing observations.
            x = pd.to_numeric(out[col], errors="raise").astype("float32")
            if np.isinf(x.to_numpy()).any():
                raise ValueError(f"Non-finite numeric value in {col}")
            out[col] = x
        for col in self.cat_cols:
            levels = self.categories[col]
            if not levels:
                raise ValueError(f"No training vocabulary for {col}")
            first = levels[0]
            if isinstance(first, int):
                x = pd.to_numeric(out[col], errors="raise")
                # Nullable integer avoids changing card1's string representation
                # from e.g. '1000' into '1000.0' in CatBoost.
                out[col] = x.astype("Int64")
            elif isinstance(first, float):
                x = pd.to_numeric(out[col], errors="raise").astype("float64")
                if np.isinf(x.to_numpy()).any():
                    raise ValueError(f"Non-finite categorical value in {col}")
                out[col] = x
            else:
                out[col] = out[col].astype("string")
        return out

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Branch A: fixed training vocabulary, with unknown values as missing.
        # Branch B: string categories, with a distinct missing-category sentinel.
        normalized = self._normalize(frame)
        lgb_x = normalized.copy()
        cb_x = normalized.copy()
        for col in self.cat_cols:
            lgb_x[col] = pd.Categorical(normalized[col], categories=self.categories[col])
            cb_x[col] = normalized[col].astype("string").fillna(self.missing_category).astype(str)
        p_lgb = np.asarray(self.lightgbm.predict(lgb_x,
                           num_iteration=self.lightgbm.current_iteration(), num_threads=self.threads), dtype="float64")
        p_cb = np.asarray(self.catboost.predict_proba(cb_x, thread_count=self.threads)[:, 1], dtype="float64")
        risk = self.weights["lightgbm_weight"] * p_lgb + self.weights["catboost_weight"] * p_cb
        scores = pd.DataFrame({"lightgbm_score": p_lgb, "catboost_score": p_cb, "risk_score": risk},
                              index=frame.index)
        if not np.isfinite(scores.to_numpy()).all() or not ((scores >= 0) & (scores <= 1)).all().all():
            raise ValueError("Invalid model score")
        return scores


def select_review_queue(ids, scores, review_rate: float = 0.01) -> np.ndarray:
    """Select exactly floor(rate * N) indices: score descending, ID ascending."""
    ids, scores = np.asarray(ids), np.asarray(scores, dtype="float64")
    if ids.ndim != 1 or scores.ndim != 1 or len(ids) != len(scores):
        raise ValueError("IDs and scores must be aligned one-dimensional arrays")
    if pd.isna(ids).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Transaction IDs must be non-null and unique")
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Risk scores must be finite and in [0, 1]")
    if not 0 <= review_rate <= 1:
        raise ValueError("Review rate must be in [0, 1]")
    return np.lexsort((ids, -scores))[:int(np.floor(review_rate * len(ids)))]


def signature_dataframe(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Represent prepared features as the public MLflow input contract.

    All numeric inputs are double (so null/missing values are allowed).
    Numeric category IDs are normalized back to their original types in predict.
    """
    out = frame.loc[:, config["feature_cols"]].copy()
    for col in config["feature_cols"]:
        categories = config["lightgbm"]["categories"].get(col)
        if categories and isinstance(categories[0], str):
            out[col] = out[col].astype("string").astype(object).where(out[col].notna(), None)
        else:
            out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
    return out
