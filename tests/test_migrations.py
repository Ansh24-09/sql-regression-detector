from sqlregress.migrations import ignored_files, migration_files, migration_id, read_migration, split_sql, transactional


def _write(d, *names):
    for n in names:
        (d / n).parent.mkdir(parents=True, exist_ok=True)
        (d / n).write_text("SELECT 1;")


def _ids(d):
    return [migration_id(p) for p in migration_files(d)]


def test_split_respects_quotes_comments_and_function_bodies():
    fn = "CREATE FUNCTION f() RETURNS int LANGUAGE plpgsql AS $body$ BEGIN; -- keep\n RETURN 1; END $body$"
    text = f"""
        INSERT INTO t VALUES ('a;b', 'it''s; fine', E'x\\';y'); -- trailing; comment
        /* outer; /* nested; */ still; */ {fn};
        SELECT "odd;name", 'C:\\', $1 FROM t
    """
    got = split_sql(text)
    assert got == ["INSERT INTO t VALUES ('a;b', 'it''s; fine', E'x\\';y')", fn,
                   "SELECT \"odd;name\", 'C:\\', $1 FROM t"]


def test_split_ignores_empty_statements():
    assert split_sql(";; -- nothing\n/* here */ ;") == []


def test_order_is_numeric_not_alphabetic(tmp_path):
    _write(tmp_path, "10_c.sql", "2_b.sql", "1_a.sql")
    assert _ids(tmp_path) == ["1_a.sql", "2_b.sql", "10_c.sql"]


def test_flyway_order_and_undo_files(tmp_path):
    _write(tmp_path, "V10__d.sql", "V1.1__b.sql", "V1__a.sql", "V2__c.sql", "R__views.sql", "U2__c.sql")
    assert _ids(tmp_path) == ["V1__a.sql", "V1.1__b.sql", "V2__c.sql", "V10__d.sql", "R__views.sql"]


def test_subfolders_flyway_is_read_and_the_rest_is_reported(tmp_path):
    _write(tmp_path, "V1__a.sql", "2025/V2__b.sql", "old/3_c.sql", "old/3_c.down.sql")
    assert _ids(tmp_path) == ["V1__a.sql", "V2__b.sql"]
    assert [p.name for p in ignored_files(tmp_path)] == ["3_c.sql"]


def test_golang_migrate_down_files_are_ignored(tmp_path):
    _write(tmp_path, "1_a.up.sql", "1_a.down.sql", "2_b_up.sql", "2_b_down.sql", "3_drill_down.sql")
    assert _ids(tmp_path) == ["1_a.up.sql", "2_b_up.sql", "3_drill_down.sql"]


def test_prisma_folders_have_distinct_ids(tmp_path):
    _write(tmp_path, "20240101_init/migration.sql", "20240201_more/migration.sql")
    assert _ids(tmp_path) == ["20240101_init/migration.sql", "20240201_more/migration.sql"]


def test_down_section_is_dropped(tmp_path):
    for up, down in (("-- migrate:up", "-- migrate:down"), ("-- +goose Up", "-- +goose Down"),
                     ("-- +migrate Up", "-- +migrate Down"),
                     ("-- Up Migration", "-- Down Migration")):
        f = tmp_path / "1.sql"
        f.write_text(f"{up}\nCREATE TABLE a (x int);\n\n{down}\nDROP TABLE a;\n")
        assert split_sql(read_migration(f)) == ["CREATE TABLE a (x int)"]


def test_comment_mentioning_down_is_not_a_down_section(tmp_path):
    f = tmp_path / "1.sql"
    f.write_text("-- Down migration: rebuild the index\nDROP INDEX i;")
    assert split_sql(read_migration(f)) == ["DROP INDEX i"]


def test_transactional_rewrites():
    run, skipped = transactional([
        "BEGIN", "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS i ON t (x)", "DROP INDEX CONCURRENTLY i",
        "REINDEX INDEX CONCURRENTLY i", "ALTER TABLE t DETACH PARTITION p CONCURRENTLY", "VACUUM t",
        "ALTER DATABASE d SET work_mem = '1MB'", "COMMIT"])
    assert run == ["CREATE UNIQUE INDEX IF NOT EXISTS i ON t (x)", "DROP INDEX i", "REINDEX INDEX i",
                   "ALTER TABLE t DETACH PARTITION p"]
    assert skipped == ["VACUUM t", "ALTER DATABASE d SET work_mem = '1MB'"]
