-- Representative data: enough rows that Postgres picks the plans it would pick in production.
SELECT setseed(0.42);
INSERT INTO users
SELECT g, 'user' || g || '@example.com', (ARRAY['IN','US','DE','BR'])[1 + g % 4],
       timestamptz '2024-01-01 00:00+00' + g * interval '10 minutes'
FROM generate_series(1, 50000) g;
INSERT INTO products
SELECT g, 'Product ' || g, (ARRAY['books','games','garden','music','tools'])[1 + g % 5],
       round((5 + random() * 200)::numeric, 2)
FROM generate_series(1, 5000) g;
INSERT INTO purchases
SELECT g, 1 + floor(50000 * power(random(), 2))::bigint, (ARRAY['paid','paid','paid','refunded'])[1 + g % 4],
       timestamptz '2025-01-01 00:00+00' + random() * interval '365 days'
FROM generate_series(1, 300000) g;
INSERT INTO purchase_items
SELECT p, 1 + (p * 31 + i * 997) % 5000, 1 + (p + i) % 4
FROM generate_series(1, 300000) p, generate_series(1, 2) i;
