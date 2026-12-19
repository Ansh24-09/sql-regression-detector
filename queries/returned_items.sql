-- TPC-H Q10, one quarter.
SELECT c_custkey, c_name, sum(l_extendedprice*(1-l_discount)) AS revenue, n_name
FROM customer JOIN orders ON c_custkey = o_custkey JOIN lineitem ON l_orderkey = o_orderkey
JOIN nation ON c_nationkey = n_nationkey
WHERE o_orderdate >= date '1993-10-01' AND o_orderdate < date '1994-01-01' AND l_returnflag = 'R'
GROUP BY c_custkey, c_name, n_name ORDER BY revenue DESC LIMIT 20;
