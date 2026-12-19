"""Thin Postgres helpers: connections, EXPLAIN, and transactional what-if runs."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg

DEFAULT_DSN = os.environ.get("SQLREGRESS_DSN", "postgresql://postgres@localhost:5432/tpch")

# Session settings that make timings reproducible enough to learn from.
STABLE_SETTINGS = {
    "jit": "off",
    "max_parallel_workers_per_gather": "0",
}


def connect(dsn: str | None = None) -> psycopg.Connection:
    # client_encoding: a database created as SQL_ASCII would otherwise hand back raw bytes.
    conn = psycopg.connect(dsn or DEFAULT_DSN, autocommit=True, client_encoding="UTF8")
    with conn.cursor() as cur:
        for k, v in STABLE_SETTINGS.items():
            cur.execute(f"SET {k} = '{v}'")
    return conn


def explain(cur: psycopg.Cursor, sql: str, analyze: bool = False) -> dict:
    """Return the top-level EXPLAIN JSON object ({"Plan": ..., ...})."""
    opts = "ANALYZE, TIMING OFF, " if analyze else ""
    cur.execute(f"EXPLAIN ({opts}FORMAT JSON) {sql.strip().rstrip(';')}")
    return cur.fetchone()[0][0]


_UNITS = {"kB": 1, "MB": 1024, "GB": 1024 * 1024, "TB": 1024 * 1024 * 1024}


def parse_mem_kb(value: str) -> float:
    m = re.fullmatch(r"\s*(\d+)\s*(kB|MB|GB|TB)?\s*", value)
    if not m:
        raise ValueError(f"cannot parse memory setting {value!r}")
    return float(m.group(1)) * _UNITS[m.group(2) or "kB"]


def session_config(cur: psycopg.Cursor) -> dict:
    """Planner-relevant settings that are fed to the model as features."""
    out = {}
    for name in ("work_mem", "random_page_cost", "effective_cache_size"):
        cur.execute(f"SHOW {name}")
        out[name] = cur.fetchone()[0]
    return {
        "work_mem_kb": parse_mem_kb(out["work_mem"]),
        "random_page_cost": float(out["random_page_cost"]),
        "effective_cache_size_kb": parse_mem_kb(out["effective_cache_size"]),
    }


@contextmanager
def what_if(conn: psycopg.Connection, statements: list[str]) -> Iterator[psycopg.Cursor]:
    """Apply DDL/SET statements inside a transaction and always roll back.

    Postgres DDL is transactional, so "what would the plan be after this
    migration?" can be answered without touching the real schema.
    """
    with conn.transaction(force_rollback=True):
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
            yield cur


def split_sql(text: str) -> list[str]:
    """Split a migration file into statements (no dollar-quoting support needed here)."""
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def migration_files(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("*.sql"))
