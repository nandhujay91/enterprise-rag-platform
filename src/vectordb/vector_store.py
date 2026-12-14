
import os
from typing import Any

import numpy as np
from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector

from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    Integer,
    String,
    Text,
    cast,
    create_engine,
    func,
    select,
    text,
)

from sqlalchemy.dialects.postgresql import TSVECTOR, TSQUERY, insert
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)

from src.utils.logger import get_logger


# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()

logger = get_logger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_DIMENSION = 384

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60

logger.info(
    "Vector store configuration loaded. "
    "Embedding dimension: %s",
    EMBEDDING_DIMENSION,
)


# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_database_engine():
    """Create a connection to PostgreSQL."""

    if not DATABASE_URL:
        logger.error("DATABASE_URL is missing from the .env file.")

        raise ValueError(
            "DATABASE_URL is missing from the .env file."
        )

    logger.debug("Creating PostgreSQL database engine.")

    try:
        engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            echo=False,
        )

        logger.info("PostgreSQL database engine created.")

        return engine

    except Exception:
        logger.exception("Failed to create PostgreSQL database engine.")
        raise


# ==================================================
# DATABASE MODEL
# ==================================================

class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    """SQLAlchemy model for the document_chunks table."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    chunk_id: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSION),
        nullable=False,
    )

    source: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    document_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    source_url: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    category: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Generated automatically by PostgreSQL.
    # Do not insert or update this column manually.
    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', COALESCE(content, ''))",
            persisted=True,
        ),
    )

    created_at: Mapped[Any] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    updated_at: Mapped[Any] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


# ==================================================
# INITIALIZE VECTOR STORE
# ==================================================

def initialize_vector_store():
    """Verify pgvector and initialize the SQLAlchemy table."""

    logger.info("Starting vector store initialization.")

    engine = get_database_engine()

    try:
        with engine.begin() as connection:

            connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector")
            )

        logger.info("pgvector extension verified.")

        Base.metadata.create_all(engine)

        logger.info("Document chunks table is ready.")

        print("PostgreSQL connection successful.")
        print("pgvector extension verified.")
        print("Document chunks table ready.")

        logger.info("Vector store initialization completed.")

        return engine

    except Exception:
        logger.exception("Vector store initialization failed.")

        engine.dispose()
        raise


# ==================================================
# VECTOR VALIDATION
# ==================================================

def validate_vector(vector: Any) -> list[float]:
    """Validate an embedding before database insertion or search."""

    try:
        values = np.asarray(vector, dtype=np.float32)

    except (TypeError, ValueError):
        logger.exception("Embedding could not be converted to a numeric vector.")
        raise

    if values.ndim != 1:

        logger.error(
            "Invalid embedding dimensions. Expected 1D vector, received %sD.",
            values.ndim,
        )

        raise ValueError(
            "Embedding must be a one-dimensional vector."
        )

    if len(values) != EMBEDDING_DIMENSION:

        logger.error(
            "Embedding dimension mismatch. Expected %s, received %s.",
            EMBEDDING_DIMENSION,
            len(values),
        )

        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"received {len(values)}."
        )

    if not np.isfinite(values).all():

        logger.error("Embedding contains NaN or infinite values.")

        raise ValueError(
            "Embedding contains NaN or infinite values."
        )

    logger.debug(
        "Embedding validation successful. Dimension: %s",
        len(values),
    )

    return values.tolist()


# ==================================================
# STORE EMBEDDINGS
# ==================================================

def store_embeddings(
    embedded_chunks: list[dict[str, Any]],
) -> int:
    """
    Insert or update embedded chunks in PostgreSQL.

    Existing chunk IDs are updated instead of duplicated.
    PostgreSQL automatically regenerates search_vector
    whenever content is inserted or updated.
    """

    logger.info(
        "Starting embedding storage. Received chunks: %s",
        len(embedded_chunks),
    )

    if not embedded_chunks:

        logger.error("No embedded chunks provided.")

        raise ValueError("No embedded chunks provided.")

    required_fields = [
        "chunk_id",
        "content",
        "source",
        "document_name",
        "source_url",
        "category",
        "chunk_index",
    ]

    records = []

    for chunk in embedded_chunks:

        for field in required_fields:

            value = chunk.get(field)

            if value is None or value == "":

                logger.error(
                    "Missing required field '%s' in chunk %s.",
                    field,
                    chunk.get("chunk_id"),
                )

                raise ValueError(
                    f"Missing required field '{field}' "
                    f"in chunk {chunk.get('chunk_id')}."
                )

        records.append({
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "embedding": validate_vector(chunk.get("embedding")),
            "source": chunk["source"],
            "document_name": chunk["document_name"],
            "source_url": chunk["source_url"],
            "category": chunk["category"],
            "chunk_index": chunk["chunk_index"],
        })

    # Prevent duplicate chunk IDs within one batch.
    chunk_ids = [record["chunk_id"] for record in records]

    if len(chunk_ids) != len(set(chunk_ids)):

        logger.error("Duplicate chunk IDs found in input batch.")

        raise ValueError(
            "Duplicate chunk IDs found in input batch."
        )

    logger.info(
        "Chunk validation successful. Validated records: %s",
        len(records),
    )

    engine = get_database_engine()

    try:
        with engine.begin() as connection:

            statement = insert(DocumentChunk).values(records)

            statement = statement.on_conflict_do_update(
                index_elements=["chunk_id"],
                set_={
                    "content": statement.excluded.content,
                    "embedding": statement.excluded.embedding,
                    "source": statement.excluded.source,
                    "document_name": statement.excluded.document_name,
                    "source_url": statement.excluded.source_url,
                    "category": statement.excluded.category,
                    "chunk_index": statement.excluded.chunk_index,
                    "updated_at": func.now(),
                },
            )

            connection.execute(statement)

        logger.info(
            "Successfully stored or updated %s chunks.",
            len(records),
        )

        print(f"Successfully stored {len(records)} chunks.")

        return len(records)

    except Exception:
        logger.exception("Failed to store embeddings in PostgreSQL.")
        raise

    finally:
        engine.dispose()
        logger.debug("Database engine disposed after embedding storage.")


# ==================================================
# DATABASE COUNT
# ==================================================

def get_stored_chunk_count() -> int:
    """Return the number of records in the database."""

    logger.debug("Checking stored chunk count.")

    engine = get_database_engine()

    try:
        with engine.connect() as connection:

            count = connection.execute(
                text("SELECT COUNT(*) FROM document_chunks")
            ).scalar_one()

        logger.info(
            "Database currently contains %s chunks.",
            count,
        )

        return count

    except Exception:
        logger.exception("Failed to retrieve stored chunk count.")
        raise

    finally:
        engine.dispose()


# ==================================================
# RESULT FORMATTING
# ==================================================

def format_document_result(
    document: DocumentChunk,
) -> dict[str, Any]:
    """Convert a database document into a standard dictionary."""

    return {
        "chunk_id": document.chunk_id,
        "content": document.content,
        "source": document.source,
        "document_name": document.document_name,
        "source_url": document.source_url,
        "category": document.category,
        "chunk_index": document.chunk_index,
    }


# ==================================================
# VECTOR SIMILARITY SEARCH
# ==================================================

def search_similar_chunks(
    query_embedding: Any,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Retrieve relevant chunks using cosine similarity."""

    logger.info(
        "Starting vector similarity search. top_k=%s",
        top_k,
    )

    if top_k < 1:

        logger.error("Invalid top_k value: %s", top_k)

        raise ValueError("top_k must be at least 1.")

    vector = validate_vector(query_embedding)

    engine = get_database_engine()
    Session = sessionmaker(bind=engine)

    try:
        distance = DocumentChunk.embedding.cosine_distance(vector)

        statement = (
            select(DocumentChunk, distance.label("distance"))
            .order_by(distance)
            .limit(top_k)
        )

        results = []

        with Session() as session:

            rows = session.execute(statement).all()

            for document, cosine_distance in rows:

                result = format_document_result(document)

                result["similarity_score"] = (
                    1.0 - float(cosine_distance)
                )

                results.append(result)

        logger.info(
            "Vector similarity search completed. Results: %s",
            len(results),
        )

        return results

    except Exception:
        logger.exception("Vector similarity search failed.")
        raise

    finally:
        engine.dispose()


# ==================================================
# KEYWORD SEARCH
# ==================================================

def search_keyword_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """
    Retrieve relevant chunks using PostgreSQL full-text search.

    Uses OR matching instead of strict AND matching.
    This allows natural-language questions to retrieve
    chunks containing at least one relevant search term.
    """

    logger.info(
        "Starting keyword search. top_k=%s",
        top_k,
    )

    if not isinstance(question, str) or not question.strip():

        logger.error("Keyword search question cannot be empty.")

        raise ValueError("Search question cannot be empty.")

    if top_k < 1:

        logger.error("Invalid keyword search top_k: %s", top_k)

        raise ValueError("top_k must be at least 1.")

    engine = get_database_engine()
    Session = sessionmaker(bind=engine)

    try:
        # Step 1: Convert the question into normalized PostgreSQL terms.
        # PostgreSQL removes stop words and applies English stemming.
        normalized_query = func.plainto_tsquery(
            "english",
            question.strip(),
        )

        # Step 2: Change AND operators (&) into OR operators (|).
        # Example: refund & return becomes refund | return.
        query_text = func.replace(
            cast(normalized_query, Text),
            " & ",
            " | ",
        )

        # Step 3: Convert the modified text back into a tsquery.
        search_query = cast(query_text, TSQUERY)

        # Step 4: Calculate keyword relevance.
        keyword_rank = func.ts_rank_cd(
            DocumentChunk.search_vector,
            search_query,
        )

        # Step 5: Retrieve matching chunks.
        statement = (
            select(
                DocumentChunk,
                keyword_rank.label("keyword_rank"),
            )
            .where(
                DocumentChunk.search_vector.op("@@")(search_query)
            )
            .order_by(keyword_rank.desc())
            .limit(top_k)
        )

        results = []

        with Session() as session:

            rows = session.execute(statement).all()

            for document, rank in rows:

                result = format_document_result(document)

                result["keyword_rank_score"] = float(rank)

                results.append(result)

        logger.info(
            "Keyword search completed. Results: %s",
            len(results),
        )

        return results

    except Exception:
        logger.exception("Keyword search failed.")
        raise

    finally:
        engine.dispose()


# ==================================================
# HYBRID SEARCH — RECIPROCAL RANK FUSION
# ==================================================

def search_hybrid_chunks(
    query_embedding: Any,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """
    Combine vector search and keyword search using
    Reciprocal Rank Fusion (RRF).

    RRF score:
        1 / (rrf_k + vector_rank)
        +
        1 / (rrf_k + keyword_rank)

    A document found by both methods receives contributions
    from both rankings.
    """

    logger.info(
        "Starting hybrid search. top_k=%s, rrf_k=%s",
        top_k,
        rrf_k,
    )

    if not isinstance(question, str) or not question.strip():

        logger.error("Hybrid search question cannot be empty.")

        raise ValueError("Search question cannot be empty.")

    if top_k < 1:

        logger.error("Invalid hybrid search top_k: %s", top_k)

        raise ValueError("top_k must be at least 1.")

    if rrf_k < 1:

        logger.error("Invalid RRF constant: %s", rrf_k)

        raise ValueError("rrf_k must be at least 1.")

    try:
        # Retrieve a larger candidate set from both methods.
        candidate_k = max(top_k * 2, 20)

        logger.debug(
            "Hybrid search candidate count: %s",
            candidate_k,
        )

        vector_results = search_similar_chunks(
            query_embedding=query_embedding,
            top_k=candidate_k,
        )

        keyword_results = search_keyword_chunks(
            question=question,
            top_k=candidate_k,
        )

        logger.info(
            "Hybrid search candidates retrieved. "
            "Vector: %s | Keyword: %s",
            len(vector_results),
            len(keyword_results),
        )

        combined_results: dict[str, dict[str, Any]] = {}

        # --------------------------------------------------
        # Add vector-search rankings
        # --------------------------------------------------

        for rank, result in enumerate(vector_results, start=1):

            chunk_id = result["chunk_id"]

            combined_results[chunk_id] = {
                **result,
                "vector_rank": rank,
                "keyword_rank": None,
                "keyword_rank_score": None,
                "rrf_score": 1.0 / (rrf_k + rank),
            }

        # --------------------------------------------------
        # Add keyword-search rankings
        # --------------------------------------------------

        for rank, result in enumerate(keyword_results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id in combined_results:

                combined_results[chunk_id]["keyword_rank"] = rank

                combined_results[chunk_id]["keyword_rank_score"] = (
                    result["keyword_rank_score"]
                )

                combined_results[chunk_id]["rrf_score"] += (
                    1.0 / (rrf_k + rank)
                )

            else:

                combined_results[chunk_id] = {
                    **result,
                    "similarity_score": None,
                    "vector_rank": None,
                    "keyword_rank": rank,
                    "rrf_score": 1.0 / (rrf_k + rank),
                }

        # --------------------------------------------------
        # Sort by combined RRF score
        # --------------------------------------------------

        ranked_results = sorted(
            combined_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        final_results = ranked_results[:top_k]

        logger.info(
            "Hybrid search completed. "
            "Combined candidates: %s | Final results: %s",
            len(combined_results),
            len(final_results),
        )

        return final_results

    except Exception:
        logger.exception("Hybrid search failed.")
        raise


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    from src.ingestion.loader import load_documents
    from src.chunking.chunker import chunk_documents
    from src.embeddings.embedder import (
        load_embedding_model,
        generate_embeddings,
    )

    logger.info("Starting standalone vector database pipeline.")

    print("\nRAG VECTOR DATABASE PIPELINE")
    print("=" * 60)

    # Step 1: Load documents
    documents = load_documents()

    # Step 2: Generate chunks
    chunks = chunk_documents(documents)

    # Step 3: Load embedding model
    model = load_embedding_model()

    # Step 4: Generate embeddings
    embedded_chunks = generate_embeddings(chunks, model)

    # Step 5: Initialize database
    engine = initialize_vector_store()
    engine.dispose()

    # Step 6: Store embeddings
    stored_count = store_embeddings(embedded_chunks)

    # Step 7: Verify stored records
    database_count = get_stored_chunk_count()

    print("\nVECTOR DATABASE SUMMARY")
    print("=" * 60)
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")
    print(f"Chunks submitted: {stored_count}")
    print(f"Total database records: {database_count}")

    if database_count != stored_count:

        logger.error(
            "Database count mismatch. Submitted: %s | Stored: %s",
            stored_count,
            database_count,
        )

        raise SystemExit(
            "Database record count does not match submitted chunks."
        )

    logger.info("Standalone vector database pipeline completed successfully.")

    print("\nPASS: Embeddings stored successfully.")
