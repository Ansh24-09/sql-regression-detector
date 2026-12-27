"""The CI gate: compare every workload query's plan before and after a change.

A "change" is (pending migrations, edited query files). The base side is the
database as set up from the base branch's migrations. The head side is the
same database with the PR's new/changed migrations applied inside a
transaction that is always rolled back.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import psycopg

from .db import explain, session_config, what_if
from .diff import describe, diff_plans
from .features import walk
from .migrations import (ignored_files, migration_files, migration_id, read_migration, split_sql,
                         transactional)
from .model import RuntimeModel


TIMED_OUT = "took longer than"


@dataclass
class QueryResult:
    query: str
    status: str                 # unchanged | ok | REGRESSION | slower | improved | added | removed | error
    base_pred_ms: float | None
    head_pred_ms: float | None
    ratio: float | None
    cost_ratio: float | None
    plan_change: str
    base_actual_ms: float | None = None
    head_actual_ms: float | None = None


def _up(p: Path) -> list[str]:
    """What a migration does, for comparison only: no comments, whitespace or down section."""
    return ["".join(s.split()) for s in split_sql(read_migration(p))]


def pending_migrations(base_dir: Path, head_dir: Path) -> tuple[list[Path], list[str]]:
    """Files new in head, plus warnings for already-applied files that were edited."""
    base = {migration_id(p): p for p in migration_files(base_dir)}
    pending, warnings, seen = [], [], set()
    for p in migration_files(head_dir):
        name = migration_id(p)
        seen.add(name)
        if name not in base:
            pending.append(p)
        elif _up(p) != _up(base[name]):
            pending.append(p)
            if not name.startswith("R__"):  # Flyway repeatable migrations are meant to be edited
                warnings.append(f"`{name}` was edited after being applied; it is re-run here, "
                                "but a real deploy will NOT re-run it.")
    for name in base:
        if name not in seen:
            warnings.append(f"`{name}` was deleted; deleting an applied migration does not undo it.")
    return pending, warnings


def _queries(d: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8-sig") for p in sorted(Path(d).glob("*.sql"))}


def _first_line(e: Exception) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0]


def _inspect(conn: psycopg.Connection, cur: psycopg.Cursor, queries: dict[str, str], verify: bool,
             timeout_ms: int) -> tuple[dict, dict, dict, dict]:
    """Plan (and optionally time) each query.

    Returns plans, measured ms, planning errors and measuring problems, keyed by query name.
    """
    plans, actual, errors, unmeasured = {}, {}, {}, {}
    for name, sql in queries.items():
        stmts = split_sql(sql)
        if len(stmts) != 1:
            errors[name] = f"expected one SQL statement in the file, found {len(stmts)}"
            continue
        try:
            with conn.transaction(force_rollback=True):
                plans[name] = explain(cur, stmts[0])["Plan"]
        except psycopg.Error as e:  # e.g. a migration dropped a column this query uses
            errors[name] = _first_line(e)
            continue
        if verify:
            try:
                for _ in range(2):  # the first run warms the cache
                    with conn.transaction(force_rollback=True):  # the query may write
                        cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                        ms = explain(cur, stmts[0], analyze=True)["Execution Time"]
                actual[name] = ms
            except psycopg.errors.QueryCanceled:
                unmeasured[name] = f"{TIMED_OUT} {timeout_ms / 1000:g} s"
            except psycopg.Error as e:
                unmeasured[name] = _first_line(e)
    return plans, actual, errors, unmeasured


def _empty_tables(cur: psycopg.Cursor, plans: dict[str, dict]) -> set[str]:
    names = sorted({n["Relation Name"] for p in plans.values() for n, _, _ in walk(p) if "Relation Name" in n})
    cur.execute("SELECT relname, oid::regclass::text FROM pg_class WHERE relname = ANY(%s) "
                "AND relkind IN ('r', 'p') AND NOT relispartition AND reltuples <= 0", (names,))
    empty = set()
    for name, qualified in cur.fetchall():
        cur.execute(f"SELECT EXISTS (SELECT 1 FROM {qualified})")
        if not cur.fetchone()[0]:
            empty.add(name)
    return empty


def run_gate(conn: psycopg.Connection, model: RuntimeModel, base_root: Path, head_root: Path,
             ratio_threshold: float = 1.5, min_delta_ms: float = 5.0, verify: bool = False,
             migrations: str = "migrations", queries: str = "queries", verify_timeout_ms: int = 60_000) -> dict:
    if not (head_root / queries).is_dir():
        raise FileNotFoundError(f"directory `{queries}` not found in the repository")
    pending, warnings = pending_migrations(base_root / migrations, head_root / migrations)
    base_q, head_q = _queries(base_root / queries), _queries(head_root / queries)
    if not head_q:
        raise FileNotFoundError(f"no .sql files in `{queries}`; add one file per query to protect")
    if not migration_files(head_root / migrations):
        warnings.append(f"No .sql migrations found in `{migrations}`, so only query changes were checked.")
    ignored = [str(p.relative_to(head_root)) for p in ignored_files(head_root / migrations)]
    if ignored:
        warnings.append("Not recognised as migrations and ignored: " + ", ".join(f"`{p}`" for p in ignored[:10])
                        + (f" and {len(ignored) - 10} more" if len(ignored) > 10 else "") + ".")
    report = {
        "pending_migrations": [migration_id(p) for p in pending],
        "warnings": warnings,
        "threshold": {"ratio": ratio_threshold, "min_delta_ms": min_delta_ms},
        "results": [],
        "regressions": None,  # unknown until the comparison finishes
        "error": None,
    }

    with what_if(conn, []) as cur:
        base_cfg = session_config(cur)
        base_plans, base_act, base_err, _ = _inspect(conn, cur, base_q, verify, verify_timeout_ms)
        empty = _empty_tables(cur, base_plans)

    with what_if(conn, []) as cur:
        cur.execute("SELECT current_setting('search_path')")
        search_path = cur.fetchone()[0]
        for p in pending:
            stmts, skipped = transactional(split_sql(read_migration(p)))
            warnings += [f"`{migration_id(p)}`: skipped `{' '.join(s.split())[:80]}`, which cannot run inside "
                         "a transaction." for s in skipped]
            try:
                for stmt in stmts:
                    cur.execute(stmt)
                cur.execute("SET CONSTRAINTS ALL IMMEDIATE")  # check them, as committing this file would
                cur.execute("SET CONSTRAINTS ALL DEFERRED")
            except psycopg.Error as e:
                report["error"] = f"Migration `{migration_id(p)}` failed: {_first_line(e)}"
                if isinstance(e, psycopg.errors.UnsafeNewEnumValueUsage):
                    report["error"] += (". This can be a limit of the check rather than a bug in the migration: "
                                        "everything runs in one transaction, where a new enum value can't be used yet.")
                return report
        # A migration's own search_path is not the application's.
        cur.execute("SELECT set_config('search_path', %s, true)", (search_path,))
        head_cfg = session_config(cur)
        head_plans, head_act, head_err, unmeasured = _inspect(conn, cur, head_q, verify, verify_timeout_ms)
        empty |= _empty_tables(cur, head_plans)

    timed_out = {name for name, why in unmeasured.items() if why.startswith(TIMED_OUT)}
    if not head_plans:
        name, err = next(iter(head_err.items()))
        report["error"] = f"None of the queries could be planned. First problem, in `{name}`: {err}"
        return report
    if empty:
        warnings.append(", ".join(f"`{t}`" for t in sorted(empty)) + " had no rows in the test database, so results "
                        "for queries on them say little about production. Load representative data.")
    warnings += [f"`{name}` could not be measured: {why}" for name, why in unmeasured.items()]

    results: list[QueryResult] = []
    for name in sorted(set(base_q) | set(head_q)):
        bp, hp = base_plans.get(name), head_plans.get(name)
        if name in head_err:
            # Already broken on the base branch: report it, but this change is not to blame.
            status = "error" if name in base_err else "REGRESSION"
            results.append(QueryResult(name, status, None, None, None, None, f"query fails: {head_err[name]}"))
            continue
        if bp is None or hp is None:
            results.append(QueryResult(name, "added" if bp is None else "removed", None, None, None, None, "",
                                       base_act.get(name), head_act.get(name)))
            continue
        b_ms, h_ms = model.predict_ms([bp, hp], [base_cfg, head_cfg])
        b_cost, h_cost = model.baseline_ms([bp, hp])
        d = diff_plans(bp, hp)
        ratio = float(h_ms / b_ms)
        b_act, h_act = base_act.get(name), head_act.get(name)
        # A query that timed out took at least that long.
        h_floor = verify_timeout_ms if name in timed_out else h_act
        same = not d["changed"] and base_cfg == head_cfg and split_sql(base_q[name]) == split_sql(head_q[name])
        if not same and ratio >= ratio_threshold and h_ms - b_ms >= min_delta_ms:
            status = "REGRESSION"
        elif b_act is not None and h_floor is not None and (
                h_floor >= ratio_threshold * b_act and h_floor - b_act >= min_delta_ms):
            status = "slower"  # measured, but not predicted: timing noise, or something plans don't show
        elif same:
            status = "unchanged"
        elif ratio <= 1 / ratio_threshold and b_ms - h_ms >= min_delta_ms:
            status = "improved"
        else:
            status = "ok"
        results.append(QueryResult(name, status, float(b_ms), float(h_ms), ratio, float(h_cost / b_cost),
                                   describe(d), b_act, h_act))
    report["results"] = [asdict(r) for r in results]
    report["regressions"] = sum(r.status == "REGRESSION" for r in results)
    return report


def _ms(x):
    return "—" if x is None else (f"{x:.2f}" if x < 100 else f"{x:.0f}")


def _x(x):
    return "—" if x is None else f"{x:.2f}×"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: dict) -> str:
    if report.get("error"):
        return "\n".join([f"### 🔴 SQL plan check could not run\n\n{report['error']}", "",
                          *(f"> ⚠️ {w}" for w in report["warnings"])]).rstrip()
    n = report["regressions"]
    count = {k: sum(r["status"] == k for r in report["results"]) for k in ("slower", "error")}
    notes = []
    if count["slower"]:
        notes.append(f"{count['slower']} measured slower than before")
    if count["error"]:
        notes.append(f"{count['error']} could not be checked")
    if n:
        head = f"### 🔴 SQL plan check: {n} likely regression{'s' if n != 1 else ''}"
    else:
        head = f"### {'🟡' if notes else '🟢'} SQL plan check: no likely regressions"
    head += "".join(f", {x}" for x in notes)
    lines = [head, ""]
    if report["pending_migrations"]:
        lines.append("Migrations evaluated: " + ", ".join(f"`{m}`" for m in report["pending_migrations"]))
        lines.append("")
    for w in report["warnings"]:
        lines.append(f"> ⚠️ {w}")
    if report["warnings"]:
        lines.append("")
    verify = any(r["base_actual_ms"] is not None or r["head_actual_ms"] is not None for r in report["results"])
    hdr = "| query | status | predicted ms (base → head) | model Δ | PG cost Δ |"
    sep = "|---|---|---|---|---|"
    if verify:
        hdr += " measured ms (base → head) |"
        sep += "---|"
    lines += [hdr + " plan change |", sep + "---|"]
    order = {"REGRESSION": 0, "slower": 1, "error": 2, "improved": 3, "ok": 4, "added": 5, "removed": 6, "unchanged": 7}
    for r in sorted(report["results"], key=lambda r: (order[r["status"]], r["query"])):
        status = {"REGRESSION": "🔴 regression", "improved": "🟢 improved", "error": "⚠️ error",
                  "slower": "🟡 measured slower"}.get(r["status"], r["status"])
        row = (f"| `{r['query']}` | {status} | {_ms(r['base_pred_ms'])} → {_ms(r['head_pred_ms'])} "
               f"| {_x(r['ratio'])} | {_x(r['cost_ratio'])} |")
        if verify:
            row += f" {_ms(r['base_actual_ms'])} → {_ms(r['head_actual_ms'])} |"
        lines.append(row + f" {_cell(r['plan_change'] or '')} |")
    t = report["threshold"]
    lines += ["", f"<sub>Flagged when predicted runtime grows ≥{t['ratio']}× and by ≥{t['min_delta_ms']} ms. "
                  "Predictions come from a model trained on EXPLAIN ANALYZE runs; PG cost Δ is Postgres's own estimate.</sub>"]
    return "\n".join(lines)
