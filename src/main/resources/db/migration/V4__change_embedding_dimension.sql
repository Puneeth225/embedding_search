-- Remove the existing index before changing the vector column.
DROP INDEX IF EXISTS documents_embedding_ivfflat_idx;

-- Change the embedding dimension to match nomic-embed-text.
ALTER TABLE documents
ALTER COLUMN embedding TYPE vector(768);

-- Recreate the cosine similarity index.
CREATE INDEX documents_embedding_ivfflat_idx
    ON documents
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
