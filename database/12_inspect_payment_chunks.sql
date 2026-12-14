
-- =====================================================
-- Phase 12: RAG Evaluation
-- Inspect payment-method document chunks
-- =====================================================

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'manage_payment_methods%'
ORDER BY chunk_index;
