-- Demo target database for the index-advisor agent: a small shop with a missing index.
\connect shop
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

CREATE TABLE customers (
    id    bigserial PRIMARY KEY,
    email text UNIQUE NOT NULL,
    city  text NOT NULL
);
CREATE TABLE orders (
    id          bigserial PRIMARY KEY,
    customer_id bigint NOT NULL REFERENCES customers(id),
    status      text NOT NULL,
    total       numeric(10,2) NOT NULL,
    created_at  timestamptz NOT NULL
);   -- note: no index on orders.customer_id

INSERT INTO customers (email, city)
SELECT 'user' || g || '@shop.example', (ARRAY['Bengaluru','Hyderabad','Pune','Chennai'])[1 + g % 4]
FROM generate_series(1, 20000) g;

INSERT INTO orders (customer_id, status, total, created_at)
SELECT 1 + (random() * 19999)::int,
       (ARRAY['placed','shipped','delivered','returned'])[1 + (random() * 3)::int],
       round((random() * 5000)::numeric, 2),
       now() - (random() * interval '365 days')
FROM generate_series(1, 400000);
ANALYZE;

-- The advisor connects as this role. It owns the tables (needed for CREATE INDEX) but
-- AgentRail only lets it run EXPLAIN in read-only transactions plus validated
-- CREATE INDEX CONCURRENTLY statements after human approval.
CREATE ROLE advisor LOGIN PASSWORD 'advisor';
GRANT pg_read_all_stats TO advisor;
ALTER TABLE customers OWNER TO advisor;
ALTER TABLE orders OWNER TO advisor;

-- Generate workload so pg_stat_statements has something to report.
DO $$
BEGIN
  FOR i IN 1..150 LOOP
    PERFORM * FROM orders WHERE customer_id = (1 + (random() * 19999)::int)
      ORDER BY created_at DESC;
  END LOOP;
END $$;
