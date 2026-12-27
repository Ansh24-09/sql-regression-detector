"""The example app through prepare + gate, on a real Postgres. Runs only when SQLREGRESS_DSN is set."""
import os
import shutil
from pathlib import Path

import psycopg
import pytest

pytestmark = pytest.mark.skipif("SQLREGRESS_DSN" not in os.environ, reason="needs Postgres (set SQLREGRESS_DSN)")

ROOT = Path(__file__).resolve().parents[1]
SHOP = ROOT / "examples" / "shop"


@pytest.fixture(scope="module")
def shop():
    """A throwaway database holding the example app, and the shipped model."""
    from sqlregress import db, model, prepare
    admin = os.environ["SQLREGRESS_DSN"]
    dsn = psycopg.conninfo.make_conninfo(admin, dbname="sqlregress_test_shop")
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute("DROP DATABASE IF EXISTS sqlregress_test_shop")
        c.execute("CREATE DATABASE sqlregress_test_shop")
        conn = db.connect(dsn)
        try:
            assert prepare.prepare(conn, dsn, SHOP / "migrations", SHOP / "seed.sql")["migrations_applied"] == 2
            yield conn, model.RuntimeModel.load(str(ROOT / "models" / "model.pkl"))
        finally:
            conn.close()
            c.execute("DROP DATABASE sqlregress_test_shop")


def _gate(shop, tmp_path, migration="", query=None, name="extra", **kw):
    from sqlregress import gate
    head = tmp_path / "head"
    shutil.copytree(SHOP, head)
    (head / "migrations" / "003_change.sql").write_text(migration)
    if query:
        (head / "queries" / f"{name}.sql").write_text(query)
    rep = gate.run_gate(*shop, SHOP, head, **kw)
    return rep, {r["query"]: r for r in rep["results"]}


def test_dropped_index_is_flagged_on_a_schema_the_model_never_saw(shop, tmp_path):
    rep, by_q = _gate(shop, tmp_path, "DROP INDEX CONCURRENTLY purchase_items_product_id_idx;")
    assert by_q["product_buyers"]["status"] == "REGRESSION"
    assert rep["regressions"] == 1


def test_harmless_migration_passes(shop, tmp_path):
    rep, _ = _gate(shop, tmp_path, "BEGIN; ALTER TABLE users ADD COLUMN note text; COMMIT;")
    assert rep["regressions"] == 0 and rep["error"] is None


def test_broken_migration_is_reported_not_raised(shop, tmp_path):
    from sqlregress import gate
    rep, _ = _gate(shop, tmp_path, "DROP TABLE nope;")
    assert "003_change.sql" in rep["error"] and "nope" in gate.to_markdown(rep)


def test_dropped_column_flags_the_queries_that_use_it(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, "ALTER TABLE purchases DROP COLUMN status;")
    assert by_q["order_history"]["status"] == "REGRESSION"
    assert "query fails" in by_q["order_history"]["plan_change"]


def test_migration_search_path_does_not_leak_into_queries(shop, tmp_path):
    rep, _ = _gate(shop, tmp_path, "SET search_path = '';")
    assert rep["regressions"] == 0


def test_writing_query_is_measured_but_rolled_back(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, query="DELETE FROM purchase_items WHERE purchase_id = 1", verify=True)
    assert by_q["extra"]["head_actual_ms"] is not None
    assert shop[0].execute("SELECT count(*) FROM purchase_items WHERE purchase_id = 1").fetchone()[0] == 2


def test_slow_query_measurement_times_out(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, query="SELECT pg_sleep(5)", verify=True, verify_timeout_ms=1000)
    assert by_q["extra"]["status"] == "added" and by_q["extra"]["head_actual_ms"] is None


def test_file_with_two_statements_is_rejected_without_running(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, query="SELECT 1; DROP TABLE users CASCADE")
    assert "found 2" in by_q["extra"]["plan_change"]


def test_edited_query_with_the_same_plan_shape_is_still_compared(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, name="order_details",
                    query=(SHOP / "queries" / "order_details.sql").read_text().replace("= 42", "< 5000"))
    assert by_q["order_details"]["status"] == "REGRESSION"
    limit = "SELECT id FROM purchases ORDER BY id LIMIT {}"
    base = tmp_path / "base"
    shutil.copytree(SHOP, base)
    (base / "queries" / "page.sql").write_text(limit.format(10))
    head = tmp_path / "head"
    (head / "queries" / "page.sql").write_text(limit.format(300000))
    from sqlregress import gate
    (head / "migrations" / "003_change.sql").unlink()
    page = {r["query"]: r for r in gate.run_gate(*shop, base, head)["results"]}["page"]
    assert page["plan_change"] == "plan unchanged" and page["status"] == "REGRESSION"


def test_inserting_query_can_be_measured(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, query="INSERT INTO products VALUES (999999, 'x', 'y', 1)", verify=True)
    assert by_q["extra"]["head_actual_ms"] is not None


def test_slowdown_hidden_in_a_function_is_marked(shop, tmp_path):
    from sqlregress import gate
    rep, by_q = _gate(shop, tmp_path, name="order_history", verify=True,
                      query="SELECT pg_sleep(0.05)")
    assert by_q["order_history"]["status"] == "slower" and rep["regressions"] == 0
    assert "🟡" in gate.to_markdown(rep)


def test_nothing_checkable_is_an_error_not_a_pass(shop, tmp_path):
    from sqlregress import gate
    head = tmp_path / "head"
    (head / "migrations").mkdir(parents=True)
    (head / "queries").mkdir()
    (head / "queries" / "a.sql").write_text("SELECT * FROM users WHERE id = $1")
    rep = gate.run_gate(*shop, head, head)
    assert "None of the queries" in rep["error"] and rep["regressions"] is None


def test_empty_table_added_by_the_change_is_warned_about(shop, tmp_path):
    rep, _ = _gate(shop, tmp_path, "CREATE TABLE fresh (id int); SELECT 1;", query="SELECT * FROM fresh")
    assert any("`fresh`" in w and "no rows" in w for w in rep["warnings"])


def test_deferred_constraints_work_across_migrations(shop, tmp_path):
    from sqlregress import gate
    head = tmp_path / "head"
    shutil.copytree(SHOP, head)
    (head / "migrations" / "003_a.sql").write_text(
        "CREATE TABLE p (id int PRIMARY KEY); CREATE TABLE c (p int REFERENCES p DEFERRABLE INITIALLY DEFERRED);"
        "INSERT INTO c VALUES (1); INSERT INTO p VALUES (1);")
    (head / "migrations" / "004_b.sql").write_text(
        "ALTER TABLE c ADD COLUMN x int; INSERT INTO c VALUES (2); INSERT INTO p VALUES (2);")
    assert gate.run_gate(*shop, SHOP, head)["error"] is None


def test_query_that_starts_timing_out_is_marked_slower(shop, tmp_path):
    _, by_q = _gate(shop, tmp_path, name="order_history", query="SELECT pg_sleep(5)",
                    verify=True, verify_timeout_ms=500)
    assert by_q["order_history"]["status"] == "slower"
