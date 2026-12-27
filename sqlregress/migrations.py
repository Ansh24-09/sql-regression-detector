"""Find, order and parse SQL migrations written for common migration tools.

Supported layouts:
  * plain numbered files        001_init.sql, 20240131_add_index.sql
  * golang-migrate and similar  *.up.sql are applied, *.down.sql are ignored
  * dbmate / goose / sql-migrate / node-pg-migrate  one file, everything after the "down" marker is ignored
  * Flyway                      V1.2__x.sql by version, then R__x.sql, also in subfolders; U1__x.sql (undo) is ignored
  * Prisma / Drizzle            <timestamp>_<name>/migration.sql
"""
from __future__ import annotations

import re
from pathlib import Path

_DOWN_MARKER = re.compile(r"^\s*--\s*(migrate:down|\+goose\s+down|\+migrate\s+down|down\s+migration[ \t]*$)(?![^\W_]).*", re.I | re.M | re.S)
_FLYWAY_UNDO = re.compile(r"U\d[\d._]*__")
_FLYWAY_VERSION = re.compile(r"V(\d+(?:[._]\d+)*)__")
_DOLLAR_TAG = re.compile(r"\$(?:[^\W\d]\w*)?\$")

_TX_CONTROL = re.compile(r"(BEGIN|START\s+TRANSACTION|COMMIT|END)\b", re.I)
_CONCURRENTLY = re.compile(
    r"^((?:CREATE\s+(?:UNIQUE\s+)?INDEX|DROP\s+INDEX|REINDEX\s+(?:\([^)]*\)\s*)?\w+)\s+)CONCURRENTLY\b\s*", re.I)
_DETACH_CONCURRENTLY = re.compile(r"(\bDETACH\s+PARTITION\s+\S+)\s+CONCURRENTLY\b", re.I)
_NOT_TRANSACTIONAL = re.compile(
    r"(VACUUM|ALTER\s+SYSTEM|(?:CREATE|DROP)\s+(?:DATABASE|TABLESPACE)"
    r"|ALTER\s+(?:DATABASE|ROLE|USER)\b.*\sSET)\b", re.I | re.S)  # the last one only affects new sessions


def migration_id(path: Path) -> str:
    """Name that identifies a migration on both branches (Prisma files are all called migration.sql)."""
    return f"{path.parent.name}/{path.name}" if path.name == "migration.sql" else path.name


def _order(path: Path) -> tuple:
    name = migration_id(path)
    m = _FLYWAY_VERSION.match(name)
    if m:
        return 0, [(0, int(x), "") for x in re.split(r"[._]", m.group(1))], name
    natural = [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"([0-9]+)", name) if x]
    return (1 if name.startswith("R__") else 0), natural, name


def migration_files(directory: str | Path) -> list[Path]:
    d = Path(directory)
    files = {p for p in d.glob("*.sql") if not _is_down(p)}
    files.update(d.glob("*/migration.sql"))
    files.update(p for p in d.rglob("*__*.sql") if _FLYWAY_VERSION.match(p.name) or p.name.startswith("R__"))
    return sorted(files, key=_order)


def ignored_files(directory: str | Path) -> list[Path]:
    """SQL files in subfolders that match no supported layout, so nobody assumes they were checked."""
    d = Path(directory)
    return sorted(p for p in set(d.rglob("*.sql")) - set(migration_files(d)) if not _is_down(p))


def _is_down(path: Path) -> bool:
    if path.name.endswith(".down.sql") or _FLYWAY_UNDO.match(path.name):
        return True
    # add_drill_down.sql is a real migration; 1_users_down.sql is not if 1_users_up.sql exists
    return any(path.name.endswith(f"{sep}down.sql")
               and path.with_name(path.name.removesuffix("down.sql") + "up.sql").exists() for sep in "_-")


def read_migration(path: str | Path) -> str:
    """The "up" part of a migration file."""
    return _DOWN_MARKER.sub("", Path(path).read_text(encoding="utf-8-sig"))


def split_sql(text: str) -> list[str]:
    """Split SQL into statements and drop comments, respecting quotes and dollar-quoted bodies."""
    out: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)

    def flush() -> None:
        stmt = "".join(buf).strip()
        if stmt:
            out.append(stmt)
        buf.clear()

    while i < n:
        c = text[i]
        if text.startswith("--", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            buf.append(" ")
        elif c in "'\"":
            escapes = c == "'" and re.search(r"(?:^|\W)[eE]$", text[max(0, i - 2):i]) is not None
            j = i + 1
            while j < n:
                if escapes and text[j] == "\\":
                    j += 2
                elif text[j] != c:
                    j += 1
                elif text.startswith(c * 2, j):   # doubled quote: an escaped quote, still inside
                    j += 2
                else:
                    break
            buf.append(text[i:j + 1])
            i = j + 1
        elif c == "$" and (m := _DOLLAR_TAG.match(text, i)) and not (i and (text[i - 1].isalnum() or text[i - 1] in "_$")):
            end = text.find(m.group(), m.end())
            j = n if end < 0 else end + len(m.group())
            buf.append(text[i:j])
            i = j
        elif c == ";":
            flush()
            i += 1
        else:
            buf.append(c)
            i += 1
    flush()
    return out


def transactional(statements: list[str]) -> tuple[list[str], list[str]]:
    """Adapt migration statements so they can run inside the what-if transaction.

    Returns (statements to run, statements that had to be skipped).
    """
    run, skipped = [], []
    for s in statements:
        if _TX_CONTROL.match(s):
            continue
        if _NOT_TRANSACTIONAL.match(s):
            skipped.append(s)
            continue
        run.append(_DETACH_CONCURRENTLY.sub(r"\1", _CONCURRENTLY.sub(r"\1", s)))
    return run, skipped
