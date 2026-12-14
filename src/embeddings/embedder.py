
"""
Embedding generation for the Amazon UK Customer Support RAG Assistant.

Responsibilities:
- Load the configured Sentence Transformer model.
- Generate normalized embeddings.
- Preserve original chunk metadata.
- Validate embedding dimensions and numerical values.
- Log embedding operations and failures.
"""

from typing import Any
import math

from sentence_transformers import SentenceTransformer

from src.utils.config_loader import get_config_value
from src.utils.logger import get_logger


# ==================================================
# LOGGER
# ==================================================

logger = get_logger(__name__)


# ==================================================
# EMBEDDING CONFIGURATION
# ==================================================

MODEL_NAME = get_config_value(
    "embeddings.model_name",
    default="sentence-transformers/all-MiniLM-L6-v2",
)

EMBEDDING_DIMENSION = get_config_value(
    "embeddings.dimensions",
    default=384,
)

BATCH_SIZE = 32


# ==================================================
# VALIDATE CONFIGURATION
# ==================================================

if not isinstance(MODEL_NAME, str) or not MODEL_NAME.strip():
    raise ValueError(
        "Embedding model name must be a non-empty string."
    )

if (
    not isinstance(EMBEDDING_DIMENSION, int)
    or isinstance(EMBEDDING_DIMENSION, bool)
    or EMBEDDING_DIMENSION <= 0
):
    raise ValueError(
        "Embedding dimensions must be a positive integer."
    )


logger.info(
    "Embedding configuration loaded | Model: %s | Dimensions: %s | Batch size: %s",
    MODEL_NAME,
    EMBEDDING_DIMENSION,
    BATCH_SIZE,
)


# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

def load_embedding_model() -> SentenceTransformer:
    """
    Load the Sentence Transformers embedding model.
    """

    logger.info(
        "Loading embedding model: %s",
        MODEL_NAME,
    )

    try:
        model = SentenceTransformer(MODEL_NAME)

        actual_dimension = model.get_embedding_dimension()

        if actual_dimension != EMBEDDING_DIMENSION:
            logger.error(
                (
                    "Embedding dimension mismatch | "
                    "Configured: %s | Model: %s"
                ),
                EMBEDDING_DIMENSION,
                actual_dimension,
            )

            raise ValueError(
                f"Embedding dimension mismatch. "
                f"Configured: {EMBEDDING_DIMENSION}, "
                f"Model: {actual_dimension}"
            )

        logger.info(
            "Embedding model loaded successfully | Model: %s | Dimensions: %s",
            MODEL_NAME,
            actual_dimension,
        )

        return model

    except Exception:
        logger.exception(
            "Failed to load embedding model: %s",
            MODEL_NAME,
        )
        raise


# ==================================================
# GENERATE EMBEDDINGS
# ==================================================

def generate_embeddings(
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
) -> list[dict[str, Any]]:
    """
    Generate an embedding vector for each text chunk.

    Original chunk metadata is preserved.
    """

    if not chunks:
        logger.warning(
            "No chunks provided for embedding."
        )
        raise ValueError(
            "No chunks provided for embedding."
        )

    texts = []

    for chunk in chunks:

        content = chunk.get("content", "").strip()

        if not content:
            logger.error(
                "Empty content found in chunk: %s",
                chunk.get("chunk_id"),
            )

            raise ValueError(
                f"Empty content found in chunk: {chunk.get('chunk_id')}"
            )

        texts.append(content)

    logger.info(
        "Starting embedding generation | Chunks: %s | Batch size: %s",
        len(texts),
        BATCH_SIZE,
    )

    try:
        vectors = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    except Exception:
        logger.exception(
            "Embedding generation failed for %s chunks.",
            len(texts),
        )
        raise

    if len(vectors) != len(chunks):
        logger.error(
            (
                "Embedding count mismatch | "
                "Input chunks: %s | Generated vectors: %s"
            ),
            len(chunks),
            len(vectors),
        )

        raise ValueError(
            "Embedding count does not match the number of input chunks."
        )

    embedded_chunks = []

    for chunk, vector in zip(chunks, vectors):

        embedded_chunk = {
            **chunk,
            "embedding": vector,
        }

        embedded_chunks.append(embedded_chunk)

    logger.info(
        "Embeddings generated successfully | Vectors: %s | Dimensions: %s",
        len(embedded_chunks),
        EMBEDDING_DIMENSION,
    )

    return embedded_chunks


# ==================================================
# VALIDATE EMBEDDINGS
# ==================================================

def validate_embeddings(
    embedded_chunks: list[dict[str, Any]],
) -> bool:
    """
    Validate generated embedding vectors.

    Checks:
    - Embedding exists.
    - Correct vector dimension.
    - All values are finite.
    """

    if not embedded_chunks:
        logger.warning(
            "No embedded chunks available for validation."
        )

        raise ValueError(
            "No embedded chunks available."
        )

    logger.info(
        "Starting embedding validation | Chunks: %s",
        len(embedded_chunks),
    )

    all_valid = True

    for chunk in embedded_chunks:

        vector = chunk.get("embedding")

        if vector is None:
            logger.error(
                "Missing embedding: %s",
                chunk.get("chunk_id"),
            )

            all_valid = False
            continue

        if len(vector) != EMBEDDING_DIMENSION:
            logger.error(
                "Invalid vector dimension: %s | Expected: %s | Actual: %s",
                chunk.get("chunk_id"),
                EMBEDDING_DIMENSION,
                len(vector),
            )

            all_valid = False
            continue

        if not all(
            math.isfinite(float(value))
            for value in vector
        ):
            logger.error(
                "Invalid numerical value in embedding: %s",
                chunk.get("chunk_id"),
            )

            all_valid = False

    if all_valid:
        logger.info(
            "Embedding validation passed | Valid vectors: %s | Dimensions: %s",
            len(embedded_chunks),
            EMBEDDING_DIMENSION,
        )

    else:
        logger.warning(
            "Embedding validation failed."
        )

    return all_valid


# ==================================================
# STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    from src.ingestion.loader import load_documents
    from src.chunking.chunker import chunk_documents

    logger.info(
        "Starting standalone embedding pipeline."
    )

    # Step 1: Load original documents.
    documents = load_documents()

    # Step 2: Generate text chunks.
    chunks = chunk_documents(documents)

    # Step 3: Load embedding model.
    model = load_embedding_model()

    # Step 4: Generate embeddings.
    embedded_chunks = generate_embeddings(
        chunks,
        model,
    )

    # Step 5: Validate embeddings.
    validation_passed = validate_embeddings(
        embedded_chunks
    )

    print("\nEMBEDDING SUMMARY")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Total chunks: {len(embedded_chunks)}")
    print(f"Vector dimensions: {EMBEDDING_DIMENSION}")
    print(
        f"Validation: {'PASS' if validation_passed else 'FAIL'}"
    )

    if embedded_chunks:
        first_chunk = embedded_chunks[0]

        print("\nFIRST EMBEDDING PREVIEW")
        print("=" * 60)
        print(f"Chunk ID: {first_chunk['chunk_id']}")
        print(f"Document: {first_chunk['document_name']}")
        print(
            f"Vector length: {len(first_chunk['embedding'])}"
        )
        print(
            f"First 10 values: {first_chunk['embedding'][:10]}"
        )

    if not validation_passed:
        logger.error(
            "Standalone embedding pipeline failed validation."
        )
        raise SystemExit(
            "Embedding validation failed."
        )

    logger.info(
        "Standalone embedding pipeline completed successfully."
    )
