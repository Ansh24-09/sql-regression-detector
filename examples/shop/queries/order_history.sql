-- "My orders" page.
SELECT id, status, created_at FROM purchases
WHERE user_id = 1234 ORDER BY created_at DESC LIMIT 20;
