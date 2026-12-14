
-- Create table for Amazon UK RAG document chunks

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    chunk_id VARCHAR(255) NOT NULL UNIQUE,

    content TEXT NOT NULL,

    embedding VECTOR(384) NOT NULL,

    source VARCHAR(255) NOT NULL,

    document_name VARCHAR(255) NOT NULL,

    source_url TEXT NOT NULL,

    category VARCHAR(255) NOT NULL,

    chunk_index INTEGER NOT NULL,

    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,

    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);


-- Index for faster lookup by chunk ID
CREATE INDEX IF NOT EXISTS idx_document_chunks_chunk_id
ON document_chunks (chunk_id);


-- Index for filtering documents by source
CREATE INDEX IF NOT EXISTS idx_document_chunks_source
ON document_chunks (source);


-- Index for filtering by category
CREATE INDEX IF NOT EXISTS idx_document_chunks_category
ON document_chunks (category);
