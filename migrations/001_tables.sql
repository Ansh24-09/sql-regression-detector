-- TPC-H style schema (subset of columns). Applied in filename order.
CREATE TABLE region   (r_regionkey int PRIMARY KEY, r_name text NOT NULL);
CREATE TABLE nation   (n_nationkey int PRIMARY KEY, n_name text NOT NULL, n_regionkey int NOT NULL REFERENCES region);
CREATE TABLE supplier (s_suppkey int PRIMARY KEY, s_name text NOT NULL, s_nationkey int NOT NULL REFERENCES nation,
                       s_acctbal numeric(12,2) NOT NULL);
CREATE TABLE customer (c_custkey int PRIMARY KEY, c_name text NOT NULL, c_nationkey int NOT NULL REFERENCES nation,
                       c_acctbal numeric(12,2) NOT NULL, c_mktsegment text NOT NULL);
CREATE TABLE part     (p_partkey int PRIMARY KEY, p_name text NOT NULL, p_brand text NOT NULL, p_type text NOT NULL,
                       p_size int NOT NULL, p_retailprice numeric(12,2) NOT NULL);
CREATE TABLE partsupp (ps_partkey int NOT NULL REFERENCES part, ps_suppkey int NOT NULL REFERENCES supplier,
                       ps_availqty int NOT NULL, ps_supplycost numeric(12,2) NOT NULL,
                       PRIMARY KEY (ps_partkey, ps_suppkey));
CREATE TABLE orders   (o_orderkey int PRIMARY KEY, o_custkey int NOT NULL REFERENCES customer,
                       o_orderstatus char(1) NOT NULL, o_totalprice numeric(12,2) NOT NULL,
                       o_orderdate date NOT NULL, o_orderpriority text NOT NULL);
CREATE TABLE lineitem (l_orderkey int NOT NULL REFERENCES orders, l_linenumber int NOT NULL,
                       l_partkey int NOT NULL, l_suppkey int NOT NULL,
                       l_quantity numeric(12,2) NOT NULL, l_extendedprice numeric(12,2) NOT NULL,
                       l_discount numeric(12,2) NOT NULL, l_tax numeric(12,2) NOT NULL,
                       l_returnflag char(1) NOT NULL, l_linestatus char(1) NOT NULL,
                       l_shipdate date NOT NULL, l_commitdate date NOT NULL, l_receiptdate date NOT NULL,
                       l_shipmode text NOT NULL,
                       PRIMARY KEY (l_orderkey, l_linenumber));
