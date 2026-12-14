
-- =====================================================
-- Phase 12: RAG Evaluation
-- Inspect refund document chunks
-- =====================================================

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'refunds%'
ORDER BY chunk_index;
