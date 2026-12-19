"""End-to-end against a real Postgres. Runs only when SQLREGRESS_DSN is set."""
import os
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif("SQLREGRESS_DSN" not in os.environ, reason="needs Postgres (set SQLREGRESS_DSN)")

ROOT = Path(__file__).resolve().parents[1]


def test_gate_flags_dropped_primary_key(tmp_path):
    from sqlregress import datagen, db, gate, model, workload

    # Pin the schema to the two base migrations so later migrations in the
    # repo (or a PR under test) can't change what this test starts from.
    schema = tmp_path / "schema"
    schema.mkdir()
    for name in ("001_tables.sql", "002_indexes.sql"):
        shutil.copy(ROOT / "migrations" / name, schema / name)

    conn = db.connect()
    datagen.setup(conn, str(schema), sf=0.02)
    data = tmp_path / "plans.jsonl"
    workload.collect(conn, str(data), n=300, seed=1)
    m = model.train(list(workload.iter_records(str(data))))

    base = tmp_path / "base"
    head = tmp_path / "head"
    for d in (base, head):
        shutil.copytree(schema, d / "migrations")
        shutil.copytree(ROOT / "queries", d / "queries")
    (head / "migrations" / "900_drop_pk.sql").write_text("ALTER TABLE lineitem DROP CONSTRAINT lineitem_pkey;")

    rep = gate.run_gate(conn, m, base, head, verify=True, min_delta_ms=0.5)
    by_q = {r["query"]: r for r in rep["results"]}
    assert rep["pending_migrations"] == ["900_drop_pk.sql"]
    assert set(by_q) == {p.stem for p in (ROOT / "queries").glob("*.sql")}
    changed = [r for r in rep["results"] if r["plan_change"] != "plan unchanged"]
    assert changed, "dropping lineitem's primary key should change at least one plan"
    assert all(r["head_actual_ms"] is not None for r in rep["results"])
    # nothing was actually dropped
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM pg_constraint WHERE conname = 'lineitem_pkey'")
        assert cur.fetchone()[0] == 1
