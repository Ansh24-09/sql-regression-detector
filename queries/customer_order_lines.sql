-- Line items for a heavy customer (skewed key: low custkeys own many orders).
SELECT o_orderkey, l_linenumber, l_partkey, l_quantity
FROM orders JOIN lineitem ON l_orderkey = o_orderkey WHERE o_custkey = 3;
