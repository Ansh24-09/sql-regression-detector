"""Held-out-template evaluation: how well does each model predict query shapes it never saw?

For each of the 12 hand-written templates t: train on (other 11 templates
[+ randomly generated queries]) and predict every run of t. Predictions are
pooled across folds. Also reports "zero-shot": train on generated queries
only, predict all 12 templates.

usage: python scripts/generalization.py data/plans.jsonl data/gen.jsonl results/generalization.json [methods...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlregress import model as M  # noqa: E402
from sqlregress import workload  # noqa: E402
from sqlregress.features import vectorize  # noqa: E402
from sqlregress.treemodel import TreeRegressor  # noqa: E402

tpl_path, gen_path, out_path = sys.argv[1:4]
methods = sys.argv[4:] or ["pg_cost_templates_only", "pg_cost_plus_gen", "gbm_templates_only", "gbm_plus_gen",
                           "gbm_residual_plus_gen", "tree_templates_only", "tree_plus_gen", "ensemble_plus_gen"]
T = list(workload.iter_records(tpl_path))
G = list(workload.iter_records(gen_path))
R = T + G
plans = [r["plan"] for r in R]
cfgs = [r["config"] for r in R]
y = np.array([r["exec_ms"] for r in R])
ly = np.log(np.maximum(y, M.MIN_MS))
cost = np.array([p["Total Cost"] for p in plans])
X = np.array([vectorize(p, c) for p, c in zip(plans, cfgs)])
grp = np.array([r["template"] for r in R])
is_gen = grp == "gen"
templates = sorted(set(grp[~is_gen]))


def fit_predict(method, tr, te):
    base = M.CostBaseline().fit(cost[tr], y[tr])
    bl_tr, bl_te = np.log(base.predict(cost[tr])), np.log(base.predict(cost[te]))
    if method.startswith("pg_cost"):
        return np.exp(bl_te)
    if method.startswith("ensemble"):
        g = M.make_gbm().fit(X[tr], ly[tr] - bl_tr)
        m = TreeRegressor().fit([plans[i] for i in tr], [cfgs[i] for i in tr], ly[tr], bl_tr)
        lt = m.predict([plans[i] for i in te], [cfgs[i] for i in te], bl_te)
        return np.exp(0.5 * (g.predict(X[te]) + bl_te) + 0.5 * lt)
    if method.startswith("gbm_residual"):
        g = M.make_gbm().fit(X[tr], ly[tr] - bl_tr)
        return np.exp(g.predict(X[te]) + bl_te)
    if method.startswith("gbm"):
        return np.exp(M.make_gbm().fit(X[tr], ly[tr]).predict(X[te]))
    if method.startswith("tree"):
        m = TreeRegressor().fit([plans[i] for i in tr], [cfgs[i] for i in tr], ly[tr], bl_tr)
        return np.exp(m.predict([plans[i] for i in te], [cfgs[i] for i in te], bl_te))
    raise ValueError(method)


def train_mask(method, held):
    m = (grp != held) & ~is_gen
    if "plus_gen" in method:
        m |= is_gen
    return m


out = {"n_template_runs": int((~is_gen).sum()), "n_generated": int(is_gen.sum()), "templates": templates,
       "leave_one_template_out": {}, "zero_shot_generated_only": {}, "per_template_median": {}}
for method in methods:
    t0 = time.time()
    pred = np.empty(len(y))
    for t in templates:
        te = np.where(grp == t)[0]
        tr = np.where(train_mask(method, t))[0]
        pred[te] = fit_predict(method, tr, te)
    te_all = np.where(~is_gen)[0]
    q = M.q_error(pred[te_all], y[te_all])
    out["leave_one_template_out"][method] = M.summarize(q)
    out["per_template_median"][method] = {t: float(np.median(M.q_error(pred[grp == t], y[grp == t]))) for t in templates}
    print(f"{method:24s} LOTO {json.dumps({k: round(v, 2) for k, v in out['leave_one_template_out'][method].items()})}"
          f"  ({time.time() - t0:.0f}s)", flush=True)
    if "plus_gen" in method:
        tr = np.where(is_gen)[0]
        q0 = M.q_error(fit_predict(method, tr, te_all), y[te_all])
        out["zero_shot_generated_only"][method] = M.summarize(q0)
        print(f"{'':24s} zero-shot {json.dumps({k: round(v, 2) for k, v in M.summarize(q0).items()})}", flush=True)

Path(out_path).write_text(json.dumps(out, indent=2) + "\n")
