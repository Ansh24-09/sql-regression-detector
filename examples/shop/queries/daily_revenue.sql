-- Dashboard tile: revenue for one day.
SELECT sum(i.quantity * pr.price)
FROM purchases p JOIN purchase_items i ON i.purchase_id = p.id JOIN products pr ON pr.id = i.product_id
WHERE p.created_at >= '2025-06-01' AND p.created_at < '2025-06-02' AND p.status = 'paid';
