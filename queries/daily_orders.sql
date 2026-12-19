-- Orders placed on one day.
SELECT o_orderkey, o_custkey, o_totalprice FROM orders
WHERE o_orderdate = date '1996-03-14';
