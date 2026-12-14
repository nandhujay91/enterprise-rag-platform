
-- =====================================================
-- Phase 12: RAG Evaluation
-- Inspect cancellation document chunks
-- Database: amazon_rag_db
-- =====================================================

-- Retrieve cancellation chunks for manual relevance labelling

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'cancel_orders%'
ORDER BY chunk_index;
