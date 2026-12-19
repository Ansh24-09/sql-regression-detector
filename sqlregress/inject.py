"""Injected-regression benchmark: does the gate catch real regressions?

Each scenario is a realistic PR (drop an index, tune a setting, rewrite a
query). For every (scenario, workload query) pair we measure ground truth with
EXPLAIN ANALYZE on both sides, then ask three detectors whether it regressed:
  * model:     learned runtime ratio (this project),
  * pg_cost:   ratio of calibrated Postgres cost estimates,
  * any_change: flag whenever the plan changes (what naive plan-diff tools do).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from .db import explain, session_config, what_if
from .model import RuntimeModel


@dataclass
class Scenario:
    name: str
    statements: list[str]
    query_overrides: dict[str, str] = field(default_factory=dict)


SCENARIOS = [
    Scenario("drop_idx_orders_custkey", ["DROP INDEX idx_orders_custkey"]),
    Scenario("drop_idx_orders_orderdate", ["DROP INDEX idx_orders_orderdate"]),
    Scenario("drop_idx_lineitem_shipdate", ["DROP INDEX idx_lineitem_shipdate"]),
    Scenario("drop_idx_lineitem_partkey", ["DROP INDEX idx_lineitem_partkey"]),
    Scenario("drop_lineitem_pkey", ["ALTER TABLE lineitem DROP CONSTRAINT lineitem_pkey"]),
    Scenario("drop_two_order_idx", ["DROP INDEX idx_orders_custkey", "DROP INDEX idx_orders_orderdate"]),
    Scenario("tiny_work_mem", ["SET LOCAL work_mem = '64kB'"]),
    Scenario("ssd_random_page_cost", ["SET LOCAL random_page_cost = 1.1"]),
    Scenario("stats_target_1", ["ALTER TABLE lineitem ALTER COLUMN l_shipdate SET STATISTICS 1",
                                "ALTER TABLE orders ALTER COLUMN o_custkey SET STATISTICS 1",
                                "ANALYZE lineitem", "ANALYZE orders"]),
    # benign changes: a good gate stays quiet
    Scenario("add_idx_shipmode", ["CREATE INDEX idx_tmp_shipmode ON lineitem (l_shipmode)"]),
    Scenario("add_nullable_column", ["ALTER TABLE orders ADD COLUMN o_note text"]),
    Scenario("add_covering_idx", ["CREATE INDEX idx_tmp_cust_date ON orders (o_custkey, o_orderdate)"]),
    # query rewrites that defeat an index
    Scenario("rewrite_non_sargable_custkey", [], {
        "customer_orders": "SELECT o_orderkey, o_orderdate, o_totalprice FROM orders "
                           "WHERE o_custkey + 0 = 4242 ORDER BY o_orderdate DESC"}),
    Scenario("rewrite_date_cast", [], {
        "recent_shipments": "SELECT count(*), sum(l_extendedprice) FROM lineitem "
                            "WHERE l_shipdate::text >= '1998-10-01'"}),
]


def _time(cur, sql: str) -> tuple[dict, float]:
    explain(cur, sql, analyze=True)  # warm
    res = explain(cur, sql, analyze=True)
    return explain(cur, sql)["Plan"], res["Execution Time"]


def run(conn: psycopg.Connection, model: RuntimeModel, queries_dir: Path,
        ratio: float = 1.5, min_delta_ms: float = 5.0, others: dict | None = None) -> dict:
    """others: extra {name: RuntimeModel} scored on the same measured pairs."""
    others = others or {}
    queries = {p.stem: p.read_text() for p in sorted(queries_dir.glob("*.sql"))}
    base = {}
    with conn.cursor() as cur:
        cfg0 = session_config(cur)
        for name, sql in queries.items():
            base[name] = _time(cur, sql)
    rows = []
    for sc in SCENARIOS:
        with what_if(conn, sc.statements + ["SET LOCAL statement_timeout = 60000"]) as cur:
            cfg1 = session_config(cur)
            for name, sql in queries.items():
                head_sql = sc.query_overrides.get(name, sql)
                if sc.query_overrides and name not in sc.query_overrides:
                    continue
                hp, h_ms = _time(cur, head_sql)
                bp, b_ms = base[name]
                pb, ph = model.predict_ms([bp, hp], [cfg0, cfg1])
                cb, ch = model.baseline_ms([bp, hp])
                changed = (_shape(bp) != _shape(hp))
                rows.append({
                    "scenario": sc.name, "query": name,
                    "actual_base_ms": b_ms, "actual_head_ms": h_ms,
                    "truth": bool(h_ms / max(b_ms, 0.01) >= ratio and h_ms - b_ms >= min_delta_ms),
                    "model": bool(ph / pb >= ratio and ph - pb >= min_delta_ms),
                    "pg_cost": bool(ch / cb >= ratio and ch - cb >= min_delta_ms),
                    "any_change": bool(changed or cfg0 != cfg1),
                    "model_ratio": float(ph / pb), "cost_ratio": float(ch / cb),
                    "actual_ratio": h_ms / max(b_ms, 0.01),
                })
                for oname, om in others.items():
                    ob, oh = om.predict_ms([bp, hp], [cfg0, cfg1])
                    rows[-1][oname] = bool(oh / ob >= ratio and oh - ob >= min_delta_ms)
    keys = ("model", *others, "pg_cost", "any_change")
    return {"rows": rows, "summary": {d: confusion(rows, d) for d in keys}}


def _shape(plan: dict) -> list:
    from .features import walk
    return [(n["Node Type"], n.get("Relation Name"), n.get("Index Name")) for n, _, _ in walk(plan)]


def confusion(rows: list[dict], key: str) -> dict:
    tp = sum(r[key] and r["truth"] for r in rows)
    fp = sum(r[key] and not r["truth"] for r in rows)
    fn = sum((not r[key]) and r["truth"] for r in rows)
    tn = len(rows) - tp - fp - fn
    return {"caught": tp, "missed": fn, "false_alarms": fp, "true_quiet": tn,
            "recall": tp / (tp + fn) if tp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None}
