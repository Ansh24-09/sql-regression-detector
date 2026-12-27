-- Who bought this product?
SELECT DISTINCT p.user_id
FROM purchase_items i JOIN purchases p ON p.id = i.purchase_id WHERE i.product_id = 77;
