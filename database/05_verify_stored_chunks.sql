
-- Verify total stored chunks
SELECT
    COUNT(*) AS total_chunks,
    COUNT(DISTINCT chunk_id) AS unique_chunks,
    COUNT(DISTINCT source) AS source_documents
FROM document_chunks;


-- Inspect stored document chunks
SELECT
    chunk_id,
    document_name,
    source,
    chunk_index,
    vector_dims(embedding) AS embedding_dimensions
FROM document_chunks
ORDER BY source, chunk_index;
