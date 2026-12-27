"""Generate a TPC-H shaped dataset inside Postgres with plain SQL.

Deliberately includes the two things that break the optimizer's cardinality
estimates in real systems:
  * skew: o_custkey follows a power law, so a few customers own most orders;
  * correlation: l_shipdate is always within 121 days after o_orderdate, so
    predicates on both are far from independent.
"""
from __future__ import annotations

import time

import psycopg

from .migrations import migration_files, read_migration, split_sql

DATA_SQL = """
SELECT setseed({seed});
INSERT INTO region VALUES (0,'AFRICA'),(1,'AMERICA'),(2,'ASIA'),(3,'EUROPE'),(4,'MIDDLE EAST');
INSERT INTO nation SELECT g, 'NATION_' || g, g % 5 FROM generate_series(0, 24) g;
INSERT INTO supplier
  SELECT g, 'Supplier#' || g, floor(random()*25)::int, round((random()*11000 - 1000)::numeric, 2)
  FROM generate_series(1, {n_supp}) g;
INSERT INTO customer
  SELECT g, 'Customer#' || g, floor(random()*25)::int, round((random()*11000 - 1000)::numeric, 2),
         (ARRAY['AUTOMOBILE','BUILDING','FURNITURE','HOUSEHOLD','MACHINERY'])[1 + floor(random()*5)::int]
  FROM generate_series(1, {n_cust}) g;
INSERT INTO part
  SELECT g, 'part ' || g, 'Brand#' || (1 + floor(random()*5)::int) || (1 + floor(random()*5)::int),
         (ARRAY['STANDARD','SMALL','MEDIUM','LARGE','ECONOMY','PROMO'])[1 + floor(random()*6)::int]
           || ' ' || (ARRAY['ANODIZED','BURNISHED','PLATED','POLISHED','BRUSHED'])[1 + floor(random()*5)::int],
         1 + floor(random()*50)::int, round((900 + (g % 1000))::numeric, 2)
  FROM generate_series(1, {n_part}) g;
INSERT INTO partsupp
  SELECT p, ((p + i * ({n_supp} / 4)) % {n_supp}) + 1, 1 + floor(random()*9999)::int,
         round((1 + random()*999)::numeric, 2)
  FROM generate_series(1, {n_part}) p, generate_series(0, 3) i;
INSERT INTO orders
  SELECT g,
         1 + floor({n_cust} * power(random(), 3))::int,          -- power-law skew
         (ARRAY['F','O','P'])[1 + floor(random()*3)::int],
         round((1000 + random()*400000)::numeric, 2),
         date '1992-01-01' + floor(random()*2405)::int,
         (ARRAY['1-URGENT','2-HIGH','3-MEDIUM','4-NOT SPECIFIED','5-LOW'])[1 + floor(random()*5)::int]
  FROM generate_series(1, {n_orders}) g;
INSERT INTO lineitem
  SELECT l_orderkey, l_linenumber, l_partkey, l_suppkey, q,
         round(q * (900 + (l_partkey % 1000)), 2), disc, tax,
         CASE WHEN ship <= date '1995-06-17' THEN (CASE WHEN random() < 0.5 THEN 'R' ELSE 'A' END) ELSE 'N' END,
         CASE WHEN ship > date '1995-06-17' THEN 'O' ELSE 'F' END,
         ship, ship + (floor(random()*61)::int - 30), ship + 1 + floor(random()*30)::int, shipmode
  FROM (
    SELECT o.o_orderkey AS l_orderkey, g AS l_linenumber,
           1 + floor(random()*{n_part})::int AS l_partkey,
           1 + floor(random()*{n_supp})::int AS l_suppkey,
           (1 + floor(random()*50))::numeric AS q,
           round((random()*0.10)::numeric, 2) AS disc,
           round((random()*0.08)::numeric, 2) AS tax,
           o.o_orderdate + 1 + floor(random()*121)::int AS ship,   -- correlated with orderdate
           (ARRAY['AIR','MAIL','SHIP','TRUCK','RAIL','FOB','REG AIR'])[1 + floor(random()*7)::int] AS shipmode
    FROM orders o CROSS JOIN LATERAL generate_series(1, 1 + (o.o_orderkey % 7)) g
  ) s;
"""

TABLES = ["lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"]


def sizes(sf: float) -> dict:
    return {
        "n_supp": max(20, int(10_000 * sf)),
        "n_cust": max(100, int(150_000 * sf)),
        "n_part": max(100, int(200_000 * sf)),
        "n_orders": max(1000, int(1_500_000 * sf)),
    }


def setup(conn: psycopg.Connection, migrations_dir: str, sf: float = 0.05, seed: float = 0.42) -> dict:
    """Drop everything, apply migrations in order, load data, ANALYZE."""
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        for t in TABLES:
            cur.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
        for path in migration_files(migrations_dir):
            for stmt in split_sql(read_migration(path)):
                cur.execute(stmt)
        for stmt in split_sql(DATA_SQL.format(seed=seed, **sizes(sf))):
            cur.execute(stmt)
        cur.execute("ANALYZE")
        counts = {}
        for t in TABLES:
            cur.execute(f"SELECT count(*) FROM {t}")
            counts[t] = cur.fetchone()[0]
    counts["seconds"] = round(time.perf_counter() - t0, 1)
    return counts
