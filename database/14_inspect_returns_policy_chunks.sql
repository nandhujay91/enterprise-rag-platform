
-- =====================================================
-- PROJECT: Amazon UK Customer Support RAG Assistant
-- PHASE: 12 - Advanced RAG Evaluation
-- TASK: Inspect Returns Policy Chunks
-- GROUP: 3 (Chunks 11 to 13)
-- DATABASE: amazon_rag_db
-- =====================================================

-- Purpose:
-- Inspect chunks 11 to 13 from the Returns Policy document.
-- Review their content to manually identify relevant
-- chunks for the RAG ground-truth evaluation dataset.

SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
WHERE chunk_id LIKE 'returns_policy%'
  AND chunk_index BETWEEN 11 AND 13
ORDER BY chunk_index ASC;

-- =====================================================
-- END OF SCRIPT
-- =====================================================
