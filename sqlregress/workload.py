"""Parameterised TPC-H style query templates and the training-data collector.

The collector samples (template, parameters, environment) triples, runs
EXPLAIN (ANALYZE, FORMAT JSON) and writes one JSON line per execution:
the full plan (estimates + actual row counts), the measured execution time,
and the planner settings in effect. Plan diversity comes from:
  * parameter selectivity (narrow vs wide date ranges, hot vs cold customers),
  * which secondary indexes exist (dropped inside a rolled-back transaction),
  * work_mem (hash vs sort, in-memory vs spill).
We avoid enable_* switches: in Postgres they add a fake 1e10 "disable cost",
which would poison any cost-based feature.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import time
from dataclasses import dataclass
from typing import Callable

import psycopg

from .db import explain, session_config, what_if

DROPPABLE_INDEXES = [
    "idx_orders_custkey",
    "idx_orders_orderdate",
    "idx_lineitem_partkey",
    "idx_lineitem_suppkey",
    "idx_lineitem_shipdate",
    "idx_customer_nationkey",
    "idx_part_brand",
]
WORK_MEM_CHOICES = ["256kB", "1MB", "4MB", "64MB"]

D0 = dt.date(1992, 1, 1)
DMAX_DAYS = 2405


def _date(r: random.Random, lo: int = 0, hi: int = DMAX_DAYS) -> dt.date:
    return D0 + dt.timedelta(days=r.randint(lo, hi))


def _span(r: random.Random) -> int:
    # log-uniform window length: 1 day .. ~6 years
    return int(round(10 ** r.uniform(0, 3.35)))


def _cust(r: random.Random, n_cust: int) -> int:
    # hot (low keys, many orders) or cold customers
    return r.randint(1, 20) if r.random() < 0.5 else r.randint(1, n_cust)


SEGMENTS = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
SHIPMODES = ["AIR", "MAIL", "SHIP", "TRUCK", "RAIL", "FOB", "REG AIR"]
REGIONS = ["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"]


def q1(r, s):  # pricing summary report
    d = 1 + _span(r) % 2400
    return f"""SELECT l_returnflag, l_linestatus, sum(l_quantity), sum(l_extendedprice),
  sum(l_extendedprice*(1-l_discount)), avg(l_discount), count(*)
FROM lineitem WHERE l_shipdate >= date '1998-12-01' - interval '{d} days'
GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus"""


def q3(r, s):  # shipping priority
    d = _date(r)
    return f"""SELECT l_orderkey, sum(l_extendedprice*(1-l_discount)) AS revenue, o_orderdate
FROM customer JOIN orders ON c_custkey = o_custkey JOIN lineitem ON l_orderkey = o_orderkey
WHERE c_mktsegment = '{r.choice(SEGMENTS)}' AND o_orderdate < date '{d}' AND l_shipdate > date '{d}'
GROUP BY l_orderkey, o_orderdate ORDER BY revenue DESC LIMIT 10"""


def q5(r, s):  # local supplier volume
    d = _date(r)
    return f"""SELECT n_name, sum(l_extendedprice*(1-l_discount)) AS revenue
FROM customer JOIN orders ON c_custkey = o_custkey JOIN lineitem ON l_orderkey = o_orderkey
JOIN supplier ON l_suppkey = s_suppkey AND c_nationkey = s_nationkey
JOIN nation ON s_nationkey = n_nationkey JOIN region ON n_regionkey = r_regionkey
WHERE r_name = '{r.choice(REGIONS)}' AND o_orderdate >= date '{d}' AND o_orderdate < date '{d}' + {_span(r)}
GROUP BY n_name ORDER BY revenue DESC"""


def q6(r, s):  # forecasting revenue change
    d = _date(r)
    disc = r.randint(2, 9) / 100
    return f"""SELECT sum(l_extendedprice*l_discount) FROM lineitem
WHERE l_shipdate >= date '{d}' AND l_shipdate < date '{d}' + {_span(r)}
  AND l_discount BETWEEN {disc - 0.01:.2f} AND {disc + 0.01:.2f} AND l_quantity < {r.randint(5, 50)}"""


def q10(r, s):  # returned items
    d = _date(r)
    return f"""SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue, n_name
FROM customer JOIN orders ON c_custkey = o_custkey JOIN lineitem ON l_orderkey = o_orderkey
JOIN nation ON c_nationkey = n_nationkey
WHERE o_orderdate >= date '{d}' AND o_orderdate < date '{d}' + {_span(r)} AND l_returnflag = 'R'
GROUP BY c_custkey, c_name, n_name ORDER BY revenue DESC LIMIT 20"""


def q12(r, s):  # ship mode and order priority
    d = _date(r)
    m1, m2 = r.sample(SHIPMODES, 2)
    return f"""SELECT l_shipmode, sum(CASE WHEN o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END),
  sum(CASE WHEN o_orderpriority NOT IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END)
FROM orders JOIN lineitem ON o_orderkey = l_orderkey
WHERE l_shipmode IN ('{m1}','{m2}') AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
  AND l_receiptdate >= date '{d}' AND l_receiptdate < date '{d}' + {_span(r)}
GROUP BY l_shipmode ORDER BY l_shipmode"""


def q14(r, s):  # promotion effect
    d = _date(r)
    return f"""SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice*(1-l_discount) ELSE 0 END)
  / nullif(sum(l_extendedprice*(1-l_discount)), 0)
FROM lineitem JOIN part ON l_partkey = p_partkey
WHERE l_shipdate >= date '{d}' AND l_shipdate < date '{d}' + {_span(r)}"""


def cust_orders(r, s):  # OLTP-style lookup, skewed key
    return f"""SELECT o_orderkey, o_orderdate, o_totalprice FROM orders
WHERE o_custkey = {_cust(r, s['n_cust'])} ORDER BY o_orderdate DESC"""


def cust_lines(r, s):  # OLTP-style join on skewed key
    return f"""SELECT o_orderkey, l_linenumber, l_partkey, l_quantity
FROM orders JOIN lineitem ON l_orderkey = o_orderkey WHERE o_custkey = {_cust(r, s['n_cust'])}"""


def brand_lines(r, s):
    return f"""SELECT p_partkey, count(*), sum(l_quantity)
FROM part JOIN lineitem ON l_partkey = p_partkey
WHERE p_brand = 'Brand#{r.randint(1, 5)}{r.randint(1, 5)}' AND p_size < {r.randint(1, 50)}
GROUP BY p_partkey"""


def correlated_dates(r, s):  # optimizer assumes independence; data says otherwise
    d = _date(r)
    n = _span(r)
    return f"""SELECT count(*), sum(l_extendedprice) FROM orders JOIN lineitem ON l_orderkey = o_orderkey
WHERE o_orderdate >= date '{d}' AND o_orderdate < date '{d}' + {n}
  AND l_shipdate >= date '{d}' AND l_shipdate < date '{d}' + {n + 121}"""


def supplier_parts(r, s):
    return f"""SELECT s_suppkey, s_name, count(*) FROM supplier
JOIN partsupp ON ps_suppkey = s_suppkey JOIN part ON p_partkey = ps_partkey
WHERE s_nationkey = {r.randint(0, 24)} AND p_size BETWEEN {r.randint(1, 25)} AND {r.randint(26, 50)}
GROUP BY s_suppkey, s_name ORDER BY count(*) DESC LIMIT 10"""


TEMPLATES: dict[str, Callable[[random.Random, dict], str]] = {
    f.__name__: f
    for f in [q1, q3, q5, q6, q10, q12, q14, cust_orders, cust_lines, brand_lines,
              correlated_dates, supplier_parts]
}


@dataclass
class Env:
    work_mem: str
    dropped: tuple[str, ...]

    def statements(self) -> list[str]:
        return [f"SET LOCAL work_mem = '{self.work_mem}'"] + [f"DROP INDEX {i}" for i in self.dropped]


def sample_env(r: random.Random) -> Env:
    k = r.choices([0, 1, 2, 3], weights=[4, 3, 2, 1])[0]
    return Env(r.choice(WORK_MEM_CHOICES), tuple(sorted(r.sample(DROPPABLE_INDEXES, k))))


def collect(conn: psycopg.Connection, out_path: str, n: int, seed: int = 7,
            per_env: int = 24, timeout_ms: int = 20_000, warmup: bool = True,
            source: str = "templates") -> dict:
    """Collect ~n labelled plans. Each environment is a rolled-back transaction.

    source="templates": the 12 hand-written templates.
    source="random":    randomly generated join queries (template="gen").
    """
    from .querygen import random_query
    r = random.Random(seed)
    with conn.cursor() as cur:
        cur.execute("SELECT max(c_custkey) FROM customer")
        stats = {"n_cust": cur.fetchone()[0]}
    written = timeouts = 0
    t0 = time.perf_counter()
    with open(out_path, "a") as fh:
        while written < n:
            env = sample_env(r)
            with what_if(conn, env.statements() + [f"SET LOCAL statement_timeout = {timeout_ms}"]) as cur:
                cfg = session_config(cur)
                for _ in range(min(per_env, n - written)):
                    if source == "random":
                        name, sql = "gen", random_query(r, stats)
                    else:
                        name = r.choice(list(TEMPLATES))
                        sql = TEMPLATES[name](r, stats)
                    try:
                        with conn.transaction():  # savepoint: a timeout must not kill the env
                            if warmup:
                                explain(cur, sql, analyze=True)
                            res = explain(cur, sql, analyze=True)
                    except psycopg.errors.QueryCanceled:
                        timeouts += 1
                        continue
                    rec = {
                        "template": name,
                        "sql": sql,
                        "env": {"work_mem": env.work_mem, "dropped": list(env.dropped)},
                        "config": cfg,
                        "exec_ms": res["Execution Time"],
                        "plan_ms": res["Planning Time"],
                        "plan": res["Plan"],
                    }
                    fh.write(json.dumps(rec) + "\n")
                    written += 1
    return {"written": written, "timeouts": timeouts, "seconds": round(time.perf_counter() - t0, 1)}


def iter_records(path: str):
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


__all__ = ["TEMPLATES", "collect", "iter_records", "Env", "DROPPABLE_INDEXES"]
