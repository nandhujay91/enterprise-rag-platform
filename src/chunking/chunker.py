
"""
Document chunking for the Amazon UK Customer Support RAG Assistant.
"""

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.config_loader import get_config_value
from src.utils.logger import get_logger


# ==================================================
# LOGGER
# ==================================================

logger = get_logger(__name__)


# ==================================================
# CHUNKING CONFIGURATION
# ==================================================

CHUNK_SIZE = get_config_value(
    "chunking.chunk_size",
    default=2000,
)

CHUNK_OVERLAP = get_config_value(
    "chunking.chunk_overlap",
    default=300,
)

SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


# ==================================================
# VALIDATE CHUNKING CONFIGURATION
# ==================================================

if not isinstance(CHUNK_SIZE, int) or isinstance(CHUNK_SIZE, bool):
    raise ValueError("chunk_size must be an integer.")

if not isinstance(CHUNK_OVERLAP, int) or isinstance(CHUNK_OVERLAP, bool):
    raise ValueError("chunk_overlap must be an integer.")

if CHUNK_SIZE <= 0:
    raise ValueError("chunk_size must be greater than zero.")

if CHUNK_OVERLAP < 0:
    raise ValueError("chunk_overlap cannot be negative.")

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("chunk_overlap must be smaller than chunk_size.")


logger.info(
    "Chunking configuration loaded | Chunk size: %s | Overlap: %s",
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


# ==================================================
# INITIALIZE TEXT SPLITTER
# ==================================================

def create_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Create a recursive text splitter.

    Chunk size and overlap are measured in characters
    because length_function=len.
    """

    logger.debug("Initializing recursive text splitter.")

    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
        length_function=len,
        keep_separator=True,
    )


# ==================================================
# CHUNK DOCUMENTS
# ==================================================

def chunk_documents(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Split cleaned documents into smaller chunks.

    Each chunk retains its original document metadata.
    """

    if not isinstance(documents, list):
        raise TypeError("documents must be a list.")

    logger.info(
        "Starting document chunking | Documents received: %s",
        len(documents),
    )

    splitter = create_text_splitter()

    all_chunks = []
    skipped_documents = 0

    for document in documents:

        if not isinstance(document, dict):
            logger.warning(
                "Skipping invalid document entry."
            )
            skipped_documents += 1
            continue

        content = document.get("content", "")

        if not isinstance(content, str):
            logger.warning(
                "Skipping document with invalid content type."
            )
            skipped_documents += 1
            continue

        content = content.strip()

        if not content:
            logger.warning(
                "Skipping empty document: %s",
                document.get("source", "unknown"),
            )
            skipped_documents += 1
            continue

        source = document["source"]

        try:
            text_chunks = splitter.split_text(content)

            document_chunk_count = 0

            for index, chunk_text in enumerate(text_chunks, start=1):

                chunk = {
                    "chunk_id": f"{source}_{index}",
                    "source": source,
                    "file_path": document["file_path"],
                    "document_name": document.get("document_name"),
                    "source_url": document.get("source_url"),
                    "category": document.get("category"),
                    "chunk_index": index,
                    "content": chunk_text,
                }

                all_chunks.append(chunk)
                document_chunk_count += 1

            logger.info(
                "Document chunked successfully: %s | Chunks: %s",
                source,
                document_chunk_count,
            )

        except (KeyError, TypeError, ValueError):
            logger.exception(
                "Failed to chunk document: %s",
                document.get("source", "unknown"),
            )
            raise

    logger.info(
        (
            "Chunking completed | "
            "Documents received: %s | "
            "Chunks generated: %s | "
            "Skipped documents: %s"
        ),
        len(documents),
        len(all_chunks),
        skipped_documents,
    )

    return all_chunks


# ==================================================
# CHUNKING SUMMARY
# ==================================================

def print_chunking_summary(
    documents: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> None:
    """
    Display document and chunk statistics.
    """

    print("\nDOCUMENT CHUNKING SUMMARY")
    print("=" * 60)

    print(f"Documents received: {len(documents)}")
    print(f"Total chunks generated: {len(chunks)}")

    if not chunks:
        print("No chunks generated.")

        logger.warning(
            "Chunking summary contains no generated chunks."
        )

        return

    chunk_lengths = [
        len(chunk["content"])
        for chunk in chunks
    ]

    minimum_length = min(chunk_lengths)
    maximum_length = max(chunk_lengths)
    average_length = sum(chunk_lengths) / len(chunk_lengths)

    print(f"Minimum chunk length: {minimum_length}")
    print(f"Maximum chunk length: {maximum_length}")

    print(
        f"Average chunk length: {average_length:.2f}"
    )

    print("\nChunks per document:")

    for document in documents:

        source = document["source"]

        document_chunks = [
            chunk for chunk in chunks
            if chunk["source"] == source
        ]

        print(f"{source}: {len(document_chunks)} chunks")

    logger.info(
        (
            "Chunk statistics | "
            "Minimum length: %s | "
            "Maximum length: %s | "
            "Average length: %.2f"
        ),
        minimum_length,
        maximum_length,
        average_length,
    )


# ==================================================
# STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    from src.ingestion.loader import load_documents

    logger.info("Starting standalone chunking execution.")

    documents = load_documents()

    chunks = chunk_documents(documents)

    print(f"\nConfigured chunk size: {CHUNK_SIZE}")
    print(f"Configured overlap: {CHUNK_OVERLAP}")

    print_chunking_summary(documents, chunks)

    if chunks:
        print("\nFIRST CHUNK PREVIEW")
        print("=" * 60)

        first_chunk = chunks[0]

        for key, value in first_chunk.items():
            if key == "content":
                print(f"{key}: {value[:500]}")
            else:
                print(f"{key}: {value}")
