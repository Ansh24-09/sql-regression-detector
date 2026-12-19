"""Random SPJ(+aggregate) query generator over the TPC-H foreign-key graph.

Hand-written templates give 12 query shapes. A model trained on 12 shapes
learns those shapes, not how operators cost. Learned cost-model papers
(MSCN, Bao, Zero-Shot Cost Models) train on randomly generated join queries
for exactly this reason. Generated queries are tagged template="gen" so the
evaluation can keep every hand-written template out of training.
"""
from __future__ import annotations

import random

from .workload import D0, DMAX_DAYS, REGIONS, SEGMENTS, SHIPMODES

ALIAS = {"lineitem": "l", "orders": "o", "customer": "c", "part": "p", "supplier": "s",
         "partsupp": "ps", "nation": "n", "region": "r"}

# undirected FK edges: (table_a, table_b, join condition)
EDGES = [
    ("lineitem", "orders", "l.l_orderkey = o.o_orderkey"),
    ("orders", "customer", "o.o_custkey = c.c_custkey"),
    ("customer", "nation", "c.c_nationkey = n.n_nationkey"),
    ("supplier", "nation", "s.s_nationkey = n.n_nationkey"),
    ("nation", "region", "n.n_regionkey = r.r_regionkey"),
    ("lineitem", "part", "l.l_partkey = p.p_partkey"),
    ("lineitem", "supplier", "l.l_suppkey = s.s_suppkey"),
    ("partsupp", "part", "ps.ps_partkey = p.p_partkey"),
    ("partsupp", "supplier", "ps.ps_suppkey = s.s_suppkey"),
]


def _d(r):
    return D0.toordinal() + r.randint(0, DMAX_DAYS)


def _date(r):
    import datetime as dt
    return dt.date.fromordinal(_d(r))


def _span(r):
    return int(round(10 ** r.uniform(0, 3.3)))


def _preds(r: random.Random, t: str, n_cust: int) -> list[str]:
    a = ALIAS[t]
    if t == "lineitem":
        d = _date(r)
        opts = [f"{a}.l_shipdate BETWEEN date '{d}' AND date '{d}' + {_span(r)}",
                f"{a}.l_receiptdate >= date '{d}'",
                f"{a}.l_quantity < {r.randint(2, 50)}",
                f"{a}.l_discount BETWEEN {r.randint(0, 8) / 100:.2f} AND {r.randint(2, 10) / 100:.2f}",
                f"{a}.l_shipmode = '{r.choice(SHIPMODES)}'",
                f"{a}.l_returnflag = '{r.choice('RAN')}'",
                f"{a}.l_commitdate < {a}.l_receiptdate"]
    elif t == "orders":
        d = _date(r)
        hot = r.randint(1, 20) if r.random() < 0.5 else r.randint(1, n_cust)
        opts = [f"{a}.o_orderdate BETWEEN date '{d}' AND date '{d}' + {_span(r)}",
                f"{a}.o_totalprice > {r.randint(1000, 400000)}",
                f"{a}.o_orderpriority = '{r.choice(['1-URGENT', '2-HIGH', '3-MEDIUM', '4-NOT SPECIFIED', '5-LOW'])}'",
                f"{a}.o_custkey = {hot}",
                f"{a}.o_orderstatus = '{r.choice('FOP')}'"]
    elif t == "customer":
        opts = [f"{a}.c_mktsegment = '{r.choice(SEGMENTS)}'",
                f"{a}.c_acctbal > {r.randint(-1000, 10000)}",
                f"{a}.c_nationkey = {r.randint(0, 24)}",
                f"{a}.c_custkey < {r.randint(1, n_cust)}"]
    elif t == "part":
        opts = [f"{a}.p_brand = 'Brand#{r.randint(1, 5)}{r.randint(1, 5)}'",
                f"{a}.p_size < {r.randint(1, 50)}",
                f"{a}.p_type LIKE '{r.choice(['PROMO', 'STANDARD', 'SMALL', 'LARGE', 'ECONOMY', 'MEDIUM'])}%'",
                f"{a}.p_retailprice > {r.randint(900, 1900)}"]
    elif t == "supplier":
        opts = [f"{a}.s_nationkey = {r.randint(0, 24)}", f"{a}.s_acctbal > {r.randint(-1000, 10000)}"]
    elif t == "partsupp":
        opts = [f"{a}.ps_availqty < {r.randint(1, 9999)}", f"{a}.ps_supplycost < {r.randint(1, 1000)}"]
    elif t == "nation":
        opts = [f"{a}.n_nationkey < {r.randint(1, 25)}"]
    else:
        opts = [f"{a}.r_name = '{r.choice(REGIONS)}'"]
    k = r.choices([0, 1, 2], weights=[3, 5, 2])[0]
    return r.sample(opts, min(k, len(opts)))


GROUP_COLS = {"lineitem": ["l.l_returnflag", "l.l_shipmode", "l.l_partkey"], "orders": ["o.o_orderpriority", "o.o_custkey"],
              "customer": ["c.c_mktsegment", "c.c_nationkey"], "part": ["p.p_brand", "p.p_size"],
              "supplier": ["s.s_nationkey"], "partsupp": ["ps.ps_partkey"], "nation": ["n.n_name"], "region": ["r.r_name"]}
SUM_COLS = {"lineitem": "l.l_extendedprice", "orders": "o.o_totalprice", "customer": "c.c_acctbal",
            "part": "p.p_retailprice", "supplier": "s.s_acctbal", "partsupp": "ps.ps_supplycost"}
SORT_COLS = {"lineitem": "l.l_shipdate", "orders": "o.o_orderdate", "customer": "c.c_acctbal",
             "part": "p.p_retailprice", "supplier": "s.s_acctbal", "partsupp": "ps.ps_supplycost",
             "nation": "n.n_name", "region": "r.r_name"}


def random_query(r: random.Random, stats: dict) -> str:
    n_tables = r.choices([1, 2, 3, 4, 5], weights=[2, 4, 4, 2, 1])[0]
    tables = [r.choice(["lineitem", "orders", "customer", "part", "partsupp", "supplier"])]
    joins = []
    while len(tables) < n_tables:
        cand = [(a, b, c) for a, b, c in EDGES if (a in tables) != (b in tables)]
        a, b, c = r.choice(cand)
        tables.append(b if a in tables else a)
        joins.append(c)
    preds = [p for t in tables for p in _preds(r, t, stats["n_cust"])]
    frm = ", ".join(f"{t} {ALIAS[t]}" for t in tables)
    where = joins + preds
    w = (" WHERE " + " AND ".join(where)) if where else ""
    shape = r.choices(["count", "group", "topk", "rows"], weights=[3, 3, 2, 1])[0]
    big = next((t for t in tables if t in SUM_COLS), tables[0])
    if shape == "count":
        return f"SELECT count(*) FROM {frm}{w}"
    if shape == "group":
        g = r.choice([c for t in tables for c in GROUP_COLS[t]])
        agg = f"sum({SUM_COLS[big]})" if big in SUM_COLS else "count(*)"
        return f"SELECT {g}, {agg} FROM {frm}{w} GROUP BY {g}"
    if shape == "topk":
        s = SORT_COLS[big]
        return f"SELECT * FROM {frm}{w} ORDER BY {s} DESC LIMIT {r.choice([1, 10, 100])}"
    return f"SELECT {SORT_COLS[big]} FROM {frm}{w} LIMIT {r.choice([10, 1000])}"
