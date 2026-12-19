-- Sales volume for one brand's small parts.
SELECT p_partkey, count(*), sum(l_quantity)
FROM part JOIN lineitem ON l_partkey = p_partkey
WHERE p_brand = 'Brand#23' AND p_size < 10 GROUP BY p_partkey;
