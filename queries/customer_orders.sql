-- Order history page for one customer (hot path).
SELECT o_orderkey, o_orderdate, o_totalprice FROM orders
WHERE o_custkey = 4242 ORDER BY o_orderdate DESC;
