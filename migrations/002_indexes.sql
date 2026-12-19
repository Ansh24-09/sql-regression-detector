-- Secondary indexes the application relies on. Dropping or changing these is
-- exactly the kind of PR the regression gate is meant to catch.
CREATE INDEX idx_orders_custkey     ON orders (o_custkey);
CREATE INDEX idx_orders_orderdate   ON orders (o_orderdate);
CREATE INDEX idx_lineitem_partkey   ON lineitem (l_partkey);
CREATE INDEX idx_lineitem_suppkey   ON lineitem (l_suppkey);
CREATE INDEX idx_lineitem_shipdate  ON lineitem (l_shipdate);
CREATE INDEX idx_customer_nationkey ON customer (c_nationkey);
CREATE INDEX idx_part_brand         ON part (p_brand);
