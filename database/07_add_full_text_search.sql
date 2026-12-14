
-- ==================================================
-- MIGRATION 07: ADD FULL-TEXT SEARCH
-- Project: Amazon UK RAG Assistant
-- Database: amazon_rag_db
-- ==================================================

-- Step 1: Add a generated search vector column.
-- PostgreSQL automatically updates it whenever content changes.

ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
GENERATED ALWAYS AS (
    to_tsvector('english', COALESCE(content, ''))
) STORED;


-- Step 2: Create a GIN index for faster keyword searches.

CREATE INDEX IF NOT EXISTS idx_document_chunks_search_vector
ON document_chunks
USING GIN (search_vector);


-- Step 3: Verify the new column.

SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_name = 'document_chunks'
  AND column_name = 'search_vector';


-- Step 4: Verify the GIN index.

SELECT
    indexname,
    indexdef
FROM pg_indexes
WHERE tablename = 'document_chunks'
  AND indexname = 'idx_document_chunks_search_vector';


-- Step 5: Test keyword search.

SELECT
    chunk_id,
    document_name,
    ts_rank(
        search_vector,
        plainto_tsquery('english', 'refund after return')
    ) AS keyword_rank
FROM document_chunks
WHERE search_vector @@ plainto_tsquery(
    'english',
    'refund after return'
)
ORDER BY keyword_rank DESC
LIMIT 10;
