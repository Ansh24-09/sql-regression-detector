"""Runtime model, the cost-model baseline, and q-error evaluation."""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from . import __version__
from .features import FEATURE_NAMES, vectorize

MIN_MS = 0.01  # floor so log() and q-error stay finite for sub-10us queries


def q_error(pred_ms: np.ndarray, actual_ms: np.ndarray) -> np.ndarray:
    p = np.maximum(pred_ms, MIN_MS)
    a = np.maximum(actual_ms, MIN_MS)
    return np.maximum(p / a, a / p)


def summarize(q: np.ndarray) -> dict:
    return {
        "median": float(np.median(q)),
        "p90": float(np.percentile(q, 90)),
        "p95": float(np.percentile(q, 95)),
        "p99": float(np.percentile(q, 99)),
        "max": float(np.max(q)),
        "mean": float(np.mean(q)),
    }


class CostBaseline:
    """What you get from Postgres alone: log(ms) = a*log(total_cost) + b.

    This is the fair baseline. Raw cost units are not milliseconds, so we give
    the optimizer the benefit of a per-machine linear calibration.
    """

    def fit(self, cost: np.ndarray, ms: np.ndarray) -> "CostBaseline":
        self.lr = LinearRegression().fit(np.log1p(cost).reshape(-1, 1), np.log(np.maximum(ms, MIN_MS)))
        return self

    def predict(self, cost: np.ndarray) -> np.ndarray:
        return np.exp(self.lr.predict(np.log1p(np.asarray(cost, dtype=float)).reshape(-1, 1)))


@dataclass
class RuntimeModel:
    gbm: HistGradientBoostingRegressor
    baseline: CostBaseline
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    version: str = __version__

    def predict_ms(self, plans: list[dict], configs: list[dict]) -> np.ndarray:
        X = np.array([vectorize(p, c) for p, c in zip(plans, configs)])
        return np.exp(self.gbm.predict(X))

    def baseline_ms(self, plans: list[dict]) -> np.ndarray:
        return self.baseline.predict(np.array([p["Total Cost"] for p in plans]))

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "RuntimeModel":
        # Only load model files you produced yourself: pickle executes code.
        with open(path, "rb") as fh:
            m = pickle.load(fh)
        if m.feature_names != FEATURE_NAMES:
            raise ValueError("model was trained with a different feature set; retrain it")
        return m


def make_gbm(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=10,
        l2_regularization=1.0, random_state=seed)


def dataset(records: list[dict]):
    X = np.array([vectorize(r["plan"], r["config"]) for r in records])
    y = np.array([r["exec_ms"] for r in records])
    cost = np.array([r["plan"]["Total Cost"] for r in records])
    groups = np.array([r["template"] for r in records])
    return X, y, cost, groups


def train(records: list[dict], seed: int = 0) -> RuntimeModel:
    X, y, cost, _ = dataset(records)
    gbm = make_gbm(seed).fit(X, np.log(np.maximum(y, MIN_MS)))
    return RuntimeModel(gbm=gbm, baseline=CostBaseline().fit(cost, y))


def evaluate(records: list[dict], split: str = "random", seed: int = 0, test_size: float = 0.25) -> dict:
    """Hold-out q-error for the model vs the calibrated cost baseline.

    split="random":   rows shuffled; templates seen in training (optimistic).
    split="template": leave-one-template-out (honest: query shapes never seen in training).
    """
    X, y, cost, groups = dataset(records)
    ly = np.log(np.maximum(y, MIN_MS))
    idx = np.arange(len(y))
    if split == "template":
        # Leave-one-template-out: every template is predicted by a model that
        # never saw that query shape. Predictions are pooled across folds.
        te = idx
        pred = np.empty(len(y))
        bpred = np.empty(len(y))
        for t in sorted(set(groups.tolist())):
            m = groups == t
            gbm = make_gbm(seed).fit(X[~m], ly[~m])
            pred[m] = np.exp(gbm.predict(X[m]))
            bpred[m] = CostBaseline().fit(cost[~m], y[~m]).predict(cost[m])
        tr = None
    else:
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
        gbm = make_gbm(seed).fit(X[tr], ly[tr])
        pred = np.exp(gbm.predict(X[te]))
        bpred = CostBaseline().fit(cost[tr], y[tr]).predict(cost[te])
    out = {
        "split": split,
        "n_train": int(len(tr)) if split == "random" else "all other templates",
        "n_test": int(len(te)),
        "test_templates": sorted(set(groups[te].tolist())),
        "model": summarize(q_error(pred, y[te])),
        "postgres_cost_baseline": summarize(q_error(bpred, y[te])),
    }
    # Optimizer cardinality q-error at the root, for context.
    est = np.array([records[i]["plan"]["Plan Rows"] for i in te], dtype=float)
    act = np.array([records[i]["plan"].get("Actual Rows", math.nan) for i in te], dtype=float)
    ok = ~np.isnan(act)
    if ok.any():
        out["optimizer_root_cardinality"] = summarize(
            np.maximum(np.maximum(est[ok], 1) / np.maximum(act[ok], 1), np.maximum(act[ok], 1) / np.maximum(est[ok], 1)))
    return out
