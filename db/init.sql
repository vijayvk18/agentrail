-- AgentRail application schema (knowledge store). Runs once on first Postgres start.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   text NOT NULL,
    tenant_id  text NOT NULL,
    doc_id     text NOT NULL,
    heading    text,
    text       text NOT NULL,
    position   int  NOT NULL DEFAULT 0,
    embedding  vector(384) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (
                   setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
                   setweight(to_tsvector('english', text), 'B')) STORED,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS chunks_tenant_doc ON chunks (tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

-- Row-level security: even a buggy query can't read another tenant's chunks.
-- The app sets app.tenant_id per transaction (set_config(..., true)).
CREATE ROLE agentrail_app LOGIN PASSWORD 'agentrail_app';
GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO agentrail_app;
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON chunks
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
