
-- =====================================================
-- Phase 12: RAG Evaluation
-- Inspect late-delivery document chunks
-- =====================================================

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'late_deliveries%'
ORDER BY chunk_index;
