
-- =====================================================
-- Phase 12: RAG Evaluation
-- Inspect tracking document chunks
-- =====================================================

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'tracking_package%'
ORDER BY chunk_index;
