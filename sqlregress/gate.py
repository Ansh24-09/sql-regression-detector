"""The CI gate: compare every workload query's plan before and after a change.

A "change" is (pending migrations, edited query files). The base side is the
database as set up from the base branch's migrations. The head side is the
same database with the PR's new/changed migrations applied inside a
transaction that is always rolled back.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path

import psycopg

from .db import explain, migration_files, session_config, split_sql, what_if
from .diff import describe, diff_plans
from .model import RuntimeModel


@dataclass
class QueryResult:
    query: str
    status: str                 # unchanged | ok | REGRESSION | improved | added | removed
    base_pred_ms: float | None
    head_pred_ms: float | None
    ratio: float | None
    cost_ratio: float | None
    plan_change: str
    base_actual_ms: float | None = None
    head_actual_ms: float | None = None


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pending_migrations(base_dir: Path, head_dir: Path) -> tuple[list[Path], list[str]]:
    """Files new in head, plus warnings for already-applied files that were edited."""
    base = {p.name: p for p in migration_files(base_dir)}
    pending, warnings = [], []
    for p in migration_files(head_dir):
        if p.name not in base:
            pending.append(p)
        elif _sha(p) != _sha(base[p.name]):
            warnings.append(f"`{p.name}` was edited after being applied; it is re-run here, "
                            "but a real deploy will NOT re-run it.")
            pending.append(p)
    for name in base:
        if not (head_dir / name).exists():
            warnings.append(f"`{name}` was deleted; deleting an applied migration does not undo it.")
    return pending, warnings


def _queries(d: Path) -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(Path(d).glob("*.sql"))}


def run_gate(conn: psycopg.Connection, model: RuntimeModel, base_root: Path, head_root: Path,
             ratio_threshold: float = 1.5, min_delta_ms: float = 5.0, verify: bool = False) -> dict:
    pending, warnings = pending_migrations(base_root / "migrations", head_root / "migrations")
    stmts = [s for p in pending for s in split_sql(p.read_text())]
    base_q, head_q = _queries(base_root / "queries"), _queries(head_root / "queries")

    base_plans, head_plans, base_act, head_act = {}, {}, {}, {}
    with conn.cursor() as cur:
        base_cfg = session_config(cur)
        for name, sql in base_q.items():
            base_plans[name] = explain(cur, sql)["Plan"]
            if verify:
                explain(cur, sql, analyze=True)
                base_act[name] = explain(cur, sql, analyze=True)["Execution Time"]
    errors = {}
    with what_if(conn, stmts) as cur:
        head_cfg = session_config(cur)
        for name, sql in head_q.items():
            try:
                with conn.transaction():
                    head_plans[name] = explain(cur, sql)["Plan"]
                    if verify:
                        explain(cur, sql, analyze=True)
                        head_act[name] = explain(cur, sql, analyze=True)["Execution Time"]
            except psycopg.Error as e:  # e.g. a migration dropped a column this query uses
                errors[name] = str(e).strip().splitlines()[0]

    results: list[QueryResult] = []
    for name in sorted(set(base_q) | set(head_q)):
        bp, hp = base_plans.get(name), head_plans.get(name)
        if name in errors:
            results.append(QueryResult(name, "REGRESSION", None, None, None, None, f"query fails: {errors[name]}"))
            continue
        if bp is None or hp is None:
            results.append(QueryResult(name, "added" if bp is None else "removed", None, None, None, None, ""))
            continue
        b_ms, h_ms = model.predict_ms([bp, hp], [base_cfg, head_cfg])
        b_cost, h_cost = model.baseline_ms([bp, hp])
        d = diff_plans(bp, hp)
        ratio = float(h_ms / b_ms)
        if not d["changed"] and base_cfg == head_cfg:
            status = "unchanged"
        elif ratio >= ratio_threshold and h_ms - b_ms >= min_delta_ms:
            status = "REGRESSION"
        elif ratio <= 1 / ratio_threshold and b_ms - h_ms >= min_delta_ms:
            status = "improved"
        else:
            status = "ok"
        results.append(QueryResult(name, status, float(b_ms), float(h_ms), ratio, float(h_cost / b_cost),
                                   describe(d), base_act.get(name), head_act.get(name)))
    return {
        "pending_migrations": [p.name for p in pending],
        "warnings": warnings,
        "threshold": {"ratio": ratio_threshold, "min_delta_ms": min_delta_ms},
        "results": [asdict(r) for r in results],
        "regressions": sum(r.status == "REGRESSION" for r in results),
    }


def _ms(x):
    return "—" if x is None else (f"{x:.2f}" if x < 100 else f"{x:.0f}")


def _x(x):
    return "—" if x is None else f"{x:.2f}×"


def to_markdown(report: dict) -> str:
    n = report["regressions"]
    head = (f"### 🔴 SQL plan check: {n} likely regression{'s' if n != 1 else ''}" if n
            else "### 🟢 SQL plan check: no likely regressions")
    lines = [head, ""]
    if report["pending_migrations"]:
        lines.append("Migrations evaluated: " + ", ".join(f"`{m}`" for m in report["pending_migrations"]))
        lines.append("")
    for w in report["warnings"]:
        lines.append(f"> ⚠️ {w}")
    if report["warnings"]:
        lines.append("")
    verify = any(r["base_actual_ms"] is not None for r in report["results"])
    hdr = "| query | status | predicted ms (base → head) | model Δ | PG cost Δ |"
    sep = "|---|---|---|---|---|"
    if verify:
        hdr += " measured ms (base → head) |"
        sep += "---|"
    lines += [hdr + " plan change |", sep + "---|"]
    order = {"REGRESSION": 0, "improved": 1, "ok": 2, "added": 3, "removed": 4, "unchanged": 5}
    for r in sorted(report["results"], key=lambda r: (order[r["status"]], r["query"])):
        status = {"REGRESSION": "🔴 regression", "improved": "🟢 improved"}.get(r["status"], r["status"])
        row = (f"| `{r['query']}` | {status} | {_ms(r['base_pred_ms'])} → {_ms(r['head_pred_ms'])} "
               f"| {_x(r['ratio'])} | {_x(r['cost_ratio'])} |")
        if verify:
            row += f" {_ms(r['base_actual_ms'])} → {_ms(r['head_actual_ms'])} |"
        lines.append(row + f" {r['plan_change'] or ''} |")
    t = report["threshold"]
    lines += ["", f"<sub>Flagged when predicted runtime grows ≥{t['ratio']}× and by ≥{t['min_delta_ms']} ms. "
                  "Predictions come from a model trained on EXPLAIN ANALYZE runs; PG cost Δ is Postgres's own estimate.</sub>"]
    return "\n".join(lines)
