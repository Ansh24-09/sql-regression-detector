"""Build the base database for the gate: migrations, then seed data, then ANALYZE.

Files go through psql rather than the driver, so anything a team already
loads with psql works here too (COPY blocks from pg_dump, CONCURRENTLY, BEGIN/COMMIT).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import psycopg

from .migrations import migration_files, migration_id, read_migration


class PrepareError(RuntimeError):
    pass


def _psql(dsn: str, sql: str, label: str, cwd: Path) -> None:
    if not shutil.which("psql"):
        raise PrepareError("psql is not installed; install the PostgreSQL client on this runner")
    r = subprocess.run(["psql", dsn, "-X", "-q", "-v", "ON_ERROR_STOP=1", "-o", os.devnull, "-f", "-"],
                       input=sql, text=True, encoding="utf-8", capture_output=True, cwd=cwd,
                       env={**os.environ, "PGCLIENTENCODING": "UTF8"})
    if r.returncode:
        raise PrepareError(f"{label} failed on the base database:\n{r.stderr.strip()}")


def prepare(conn: psycopg.Connection, dsn: str, migrations: Path | None, seed: Path | None) -> dict:
    files = migration_files(migrations) if migrations else []
    for f in files:
        _psql(dsn, read_migration(f), migration_id(f), f.parent)
    if seed:
        if not seed.is_file():
            raise PrepareError(f"seed file {seed} not found")
        _psql(dsn, seed.read_text(encoding="utf-8-sig"), seed.name, seed.parent)
    conn.execute("ANALYZE")
    return {"migrations_applied": len(files), "seed": seed.name if seed else None}
