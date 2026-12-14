SELECT
    chunk_id,
    document_name,
    chunk_index,
    content,
    source_url
FROM document_chunks
WHERE source = 'refunds.html'
ORDER BY chunk_index;