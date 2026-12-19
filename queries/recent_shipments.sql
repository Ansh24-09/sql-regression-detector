-- Dashboard tile: shipments in the last two months.
SELECT count(*), sum(l_extendedprice) FROM lineitem
WHERE l_shipdate >= date '1998-10-01';
