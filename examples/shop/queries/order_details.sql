-- Everything one user has bought.
SELECT p.id, pr.name, i.quantity, pr.price
FROM purchases p JOIN purchase_items i ON i.purchase_id = p.id JOIN products pr ON pr.id = i.product_id
WHERE p.user_id = 42;
