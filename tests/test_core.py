import json
import random
from pathlib import Path

import numpy as np
import pytest

from sqlregress import db, diff, features, gate, migrations, model

FIX = json.loads((Path(__file__).parent / "fixtures" / "customer_order_lines.json").read_text())


def test_feature_vector_is_fixed_length_and_finite():
    for plan in (FIX["base"], FIX["head"]):
        v = features.vectorize(plan, {"work_mem_kb": 4096})
        assert len(v) == len(features.FEATURE_NAMES)
        assert all(np.isfinite(v))


def test_features_capture_join_strategy_change():
    fb = features.featurize(FIX["base"])
    fh = features.featurize(FIX["head"])
    assert fb["n_nested_loop"] >= 1 and fh["n_hash_join"] >= 1
    assert fh["n_seq_scan"] > fb["n_seq_scan"]


def test_sort_spill_feature_depends_on_work_mem():
    plan = {"Node Type": "Sort", "Total Cost": 10, "Plan Rows": 1_000_000, "Plan Width": 100}
    assert features.featurize(plan, {"work_mem_kb": 64})["sort_spill"] > 0
    assert features.featurize(plan, {"work_mem_kb": 10_000_000})["sort_spill"] == 0


def test_diff_reports_access_path_change():
    d = diff.diff_plans(FIX["base"], FIX["head"])
    assert d["changed"]
    assert "lineitem" in d["access_path_changes"]
    assert d["access_path_changes"]["lineitem"]["head"] == "Seq Scan"
    assert "Seq Scan" in diff.describe(d)


def test_diff_identical_plans_unchanged():
    d = diff.diff_plans(FIX["base"], FIX["base"])
    assert not d["changed"]
    assert diff.describe(d) == "plan unchanged"


def test_q_error_symmetric_and_floored():
    q = model.q_error(np.array([2.0, 0.5, 0.0]), np.array([1.0, 1.0, 0.0]))
    assert q.tolist() == [2.0, 2.0, 1.0]


def _synthetic_records(n=300, seed=0):
    r = random.Random(seed)
    recs = []
    for i in range(n):
        plan = json.loads(json.dumps(FIX["base"] if i % 2 else FIX["head"]))
        scale = 10 ** r.uniform(0, 3)
        plan["Total Cost"] *= scale
        plan["Plan Rows"] = int(plan["Plan Rows"] * scale)
        ms = scale * (8.0 if i % 2 == 0 else 1.0) * r.uniform(0.9, 1.1)  # head shape is 8x slower
        recs.append({"template": f"t{i % 4}", "plan": plan, "config": {"work_mem_kb": 4096},
                     "exec_ms": ms})
    return recs


@pytest.mark.parametrize("kind", model.KINDS)
def test_model_learns_what_cost_misses(tmp_path, kind):
    recs = _synthetic_records()
    m = model.train(recs, kind=kind)
    path = tmp_path / "m.pkl"
    m.save(str(path))
    m2 = model.RuntimeModel.load(str(path))
    b, h = m2.predict_ms([FIX["base"], FIX["head"]], [{"work_mem_kb": 4096}] * 2)
    assert h / b > 3, kind  # learned the plan-shape penalty that cost barely shows


def test_evaluate_reports_both_predictors():
    recs = _synthetic_records()
    res = model.evaluate(recs, split="random")
    assert res["model"]["median"] < res["postgres_cost_baseline"]["median"]
    assert model.evaluate(recs, split="template")["n_test"] == len(recs)


def test_pending_migrations(tmp_path):
    base, head = tmp_path / "base", tmp_path / "head"
    base.mkdir(), head.mkdir()
    (base / "001.sql").write_text("CREATE TABLE a (x int);")
    (base / "002.sql").write_text("CREATE INDEX i ON a (x);")
    (head / "001.sql").write_text("CREATE TABLE a (x int);")
    (head / "002.sql").write_text("CREATE INDEX i ON a (x, x);")  # edited after apply
    (head / "003.sql").write_text("DROP INDEX i;")
    (base / "000.sql").write_text("CREATE TABLE z (a int, b int);\n-- migrate:down\nDROP TABLE z;")
    (head / "000.sql").write_text("CREATE TABLE z (\n  a int, -- note\n  b int);\n-- migrate:down\nDROP TABLE IF EXISTS z;")
    pending, warnings = gate.pending_migrations(base, head)
    assert [p.name for p in pending] == ["002.sql", "003.sql"]
    assert len(warnings) == 1 and "002.sql" in warnings[0]


def test_split_sql_and_mem_parsing():
    assert migrations.split_sql("-- c\nSELECT 1;\n\nSELECT 2;") == ["SELECT 1", "SELECT 2"]
    assert db.parse_mem_kb("4MB") == 4096
    assert db.parse_mem_kb("64kB") == 64
    with pytest.raises(ValueError):
        db.parse_mem_kb("lots")


def test_markdown_report_flags_regression():
    rep = {"pending_migrations": ["003_drop.sql"], "warnings": [], "regressions": 1,
           "threshold": {"ratio": 1.5, "min_delta_ms": 5.0},
           "results": [
               {"query": "a", "status": "REGRESSION", "base_pred_ms": 3.0, "head_pred_ms": 30.0, "ratio": 10.0,
                "cost_ratio": 1.1, "plan_change": "x", "base_actual_ms": None, "head_actual_ms": None},
               {"query": "b", "status": "unchanged", "base_pred_ms": 1.0, "head_pred_ms": 1.0, "ratio": 1.0,
                "cost_ratio": 1.0, "plan_change": "plan unchanged", "base_actual_ms": None, "head_actual_ms": None}]}
    md = gate.to_markdown(rep)
    assert "1 likely regression" in md and "🔴 regression" in md
    assert md.index("`a`") < md.index("`b`")


def test_querygen_produces_connected_joins():
    from sqlregress.querygen import random_query
    r = random.Random(3)
    for _ in range(200):
        sql = random_query(r, {"n_cust": 1000})
        n_tables = sql.split(" FROM ")[1].split(" WHERE ")[0].split(" GROUP BY")[0].split(" ORDER BY")[0].split(" LIMIT")[0].count(",") + 1
        n_joins = sql.count(" = ") - sql.count("_custkey = ") + sql.count(".o_custkey = c.c_custkey")
        assert sql.startswith("SELECT ")
        assert n_joins >= n_tables - 1  # spanning tree of FK joins, no cross products


def test_tree_flatten_parents_and_depths():
    from sqlregress.treemodel import NODE_DIM, flatten
    f, parent, depth, pid = flatten([FIX["base"], FIX["head"]], [{}, {}])
    assert f.shape[1] == NODE_DIM
    assert (depth[parent >= 0] == depth[parent[parent >= 0]] + 1).all()
    assert int((parent == -1).sum()) == 2 and set(pid.tolist()) == {0, 1}
