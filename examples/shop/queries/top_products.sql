-- Best sellers in one category.
SELECT pr.id, pr.name, sum(i.quantity) AS sold
FROM products pr JOIN purchase_items i ON i.product_id = pr.id
WHERE pr.category = 'books' GROUP BY pr.id, pr.name ORDER BY sold DESC LIMIT 10;
