CREATE TABLE users (
    id         bigint PRIMARY KEY,
    email      text NOT NULL UNIQUE,
    country    text NOT NULL,
    created_at timestamptz NOT NULL
);
CREATE TABLE products (
    id       bigint PRIMARY KEY,
    name     text NOT NULL,
    category text NOT NULL,
    price    numeric(10,2) NOT NULL
);
CREATE TABLE purchases (
    id         bigint PRIMARY KEY,
    user_id    bigint NOT NULL REFERENCES users,
    status     text NOT NULL,
    created_at timestamptz NOT NULL
);
CREATE TABLE purchase_items (
    purchase_id bigint NOT NULL REFERENCES purchases,
    product_id  bigint NOT NULL REFERENCES products,
    quantity    int NOT NULL,
    PRIMARY KEY (purchase_id, product_id)
);
