
-- =====================================================
-- Phase 12: RAG Evaluation
-- Verify stored document chunks
-- Database: amazon_rag_db
-- =====================================================

-- 1. Check total chunks and documents
SELECT
    COUNT(*) AS total_chunks,
    COUNT(DISTINCT document_name) AS total_documents
FROM document_chunks;


-- 2. List all stored chunk IDs
SELECT
    chunk_id,
    document_name,
    chunk_index
FROM document_chunks
ORDER BY document_name, chunk_index;


-- 3. Check chunks for each document
SELECT
    document_name,
    COUNT(*) AS total_chunks
FROM document_chunks
GROUP BY document_name
ORDER BY document_name;


-- 4. Inspect the content of all chunks
SELECT
    chunk_id,
    document_name,
    chunk_index,
    content
FROM document_chunks
ORDER BY document_name, chunk_index;
