"""Turn a Postgres plan tree into a fixed-length feature vector.

Only optimizer *estimates* are used (rows, width, cost) plus the session
config, because at CI time we only have plain EXPLAIN output, not actuals.
The model's job is to learn where those estimates are systematically wrong.
"""
from __future__ import annotations

import math
from typing import Iterator

NODE_TYPES = [
    "Seq Scan", "Index Scan", "Index Only Scan", "Bitmap Heap Scan", "Bitmap Index Scan",
    "Nested Loop", "Hash Join", "Merge Join", "Hash", "Sort", "Incremental Sort",
    "Aggregate", "Gather", "Gather Merge", "Limit", "Materialize", "Memoize", "Unique",
    "WindowAgg", "Result", "Subquery Scan", "CTE Scan", "Append",
]
JOIN_TYPES = {"Nested Loop", "Hash Join", "Merge Join"}
SCAN_TYPES = {"Seq Scan", "Index Scan", "Index Only Scan", "Bitmap Heap Scan"}


def _slug(t: str) -> str:
    return t.lower().replace(" ", "_")


def walk(node: dict, depth: int = 0, parent: dict | None = None) -> Iterator[tuple[dict, int, dict | None]]:
    yield node, depth, parent
    for child in node.get("Plans", []) or []:
        yield from walk(child, depth + 1, node)


def _l(x: float) -> float:
    return math.log1p(max(float(x), 0.0))


def self_cost(node: dict) -> float:
    kids = node.get("Plans", []) or []
    return max(node.get("Total Cost", 0.0) - sum(k.get("Total Cost", 0.0) for k in kids), 0.0)


def featurize(plan: dict, config: dict | None = None) -> dict[str, float]:
    """plan: the "Plan" object from EXPLAIN (FORMAT JSON)."""
    config = config or {}
    work_mem_kb = float(config.get("work_mem_kb", 4096))
    f: dict[str, float] = {}
    for t in NODE_TYPES + ["other"]:
        s = _slug(t)
        f[f"n_{s}"] = 0.0
        f[f"rows_{s}"] = 0.0
        f[f"cost_{s}"] = 0.0

    depth_max = n_nodes = 0
    max_rows = sum_lrows = 0.0
    nl_inner_seq = 0.0          # nested loop whose inner side is a seq scan: classic bad plan
    nl_outer_rows = 0.0         # sum log(outer rows) feeding nested loops (repeat-count risk)
    sort_spill = hash_spill = 0.0
    loops_scale = 0.0           # log of estimated rescans of parameterised index scans
    for node, depth, parent in walk(plan):
        t = node.get("Node Type", "other")
        s = _slug(t) if t in NODE_TYPES else "other"
        rows = float(node.get("Plan Rows", 0))
        width = float(node.get("Plan Width", 0))
        f[f"n_{s}"] += 1
        f[f"rows_{s}"] += _l(rows)
        f[f"cost_{s}"] += self_cost(node)
        n_nodes += 1
        depth_max = max(depth_max, depth)
        max_rows = max(max_rows, rows)
        sum_lrows += _l(rows)
        est_kb = rows * width / 1024.0
        if t in ("Sort", "Incremental Sort") and est_kb > work_mem_kb:
            sort_spill += _l(est_kb / work_mem_kb)
        if t == "Hash" and est_kb > work_mem_kb:
            hash_spill += _l(est_kb / work_mem_kb)
        if t == "Nested Loop":
            kids = node.get("Plans", []) or []
            if len(kids) == 2:
                outer, inner = kids
                nl_outer_rows += _l(outer.get("Plan Rows", 0))
                if inner.get("Node Type") == "Seq Scan" or (
                    inner.get("Node Type") == "Materialize"
                    and (inner.get("Plans") or [{}])[0].get("Node Type") == "Seq Scan"):
                    nl_inner_seq += 1
                if inner.get("Node Type") in SCAN_TYPES:
                    loops_scale += _l(outer.get("Plan Rows", 0)) + _l(inner.get("Plan Rows", 0))

    for t in NODE_TYPES + ["other"]:
        f[f"cost_{_slug(t)}"] = _l(f[f"cost_{_slug(t)}"])

    f.update({
        "total_cost": _l(plan.get("Total Cost", 0.0)),
        "startup_cost": _l(plan.get("Startup Cost", 0.0)),
        "root_rows": _l(plan.get("Plan Rows", 0.0)),
        "depth": float(depth_max),
        "n_nodes": float(n_nodes),
        "n_joins": sum(f[f"n_{_slug(j)}"] for j in JOIN_TYPES),
        "max_rows": _l(max_rows),
        "sum_log_rows": sum_lrows,
        "nl_inner_seq": nl_inner_seq,
        "nl_outer_rows": nl_outer_rows,
        "nl_loops_scale": loops_scale,
        "sort_spill": sort_spill,
        "hash_spill": hash_spill,
        "work_mem_kb": _l(work_mem_kb),
        "random_page_cost": float(config.get("random_page_cost", 4.0)),
    })
    return f


FEATURE_NAMES = sorted(featurize({"Node Type": "Result", "Total Cost": 0, "Plan Rows": 1, "Plan Width": 4}))


def vectorize(plan: dict, config: dict | None = None) -> list[float]:
    f = featurize(plan, config)
    return [f[k] for k in FEATURE_NAMES]
