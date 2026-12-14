
import numpy as np

from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents
from src.embeddings.embedder import (
    load_embedding_model,
    generate_embeddings,
    EMBEDDING_DIMENSION,
)


def test_embeddings():

    print("\nEMBEDDING VALIDATION")
    print("=" * 60)

    # Step 1: Load documents
    documents = load_documents()

    # Step 2: Generate chunks
    chunks = chunk_documents(documents)

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")

    # Step 3: Load embedding model
    model = load_embedding_model()

    # Step 4: Generate embeddings
    embedded_chunks = generate_embeddings(chunks, model)

    all_passed = True

    # Check 1: Number of embedded chunks
    count_check = len(embedded_chunks) == len(chunks)

    print(
        f"\nChunk count validation: "
        f"{'PASS' if count_check else 'FAIL'}"
    )

    if not count_check:
        all_passed = False

    # Check 2: Vector dimensions
    dimension_check = all(
        len(chunk["embedding"]) == EMBEDDING_DIMENSION
        for chunk in embedded_chunks
    )

    print(
        f"Vector dimension validation: "
        f"{'PASS' if dimension_check else 'FAIL'}"
    )

    if not dimension_check:
        all_passed = False

    # Check 3: Numerical values
    numerical_check = all(
        np.isfinite(chunk["embedding"]).all()
        for chunk in embedded_chunks
    )

    print(
        f"Numerical value validation: "
        f"{'PASS' if numerical_check else 'FAIL'}"
    )

    if not numerical_check:
        all_passed = False

    # Check 4: Original metadata preservation
    metadata_fields = [
        "chunk_id",
        "source",
        "file_path",
        "document_name",
        "source_url",
        "category",
        "chunk_index",
        "content",
    ]

    metadata_check = all(
        all(field in chunk for field in metadata_fields)
        for chunk in embedded_chunks
    )

    print(
        f"Metadata preservation: "
        f"{'PASS' if metadata_check else 'FAIL'}"
    )

    if not metadata_check:
        all_passed = False

    # Check 5: Unique chunk IDs
    chunk_ids = [
        chunk["chunk_id"]
        for chunk in embedded_chunks
    ]

    unique_id_check = len(chunk_ids) == len(set(chunk_ids))

    print(
        f"Unique chunk ID validation: "
        f"{'PASS' if unique_id_check else 'FAIL'}"
    )

    if not unique_id_check:
        all_passed = False

    # Check 6: Embedding normalization
    normalization_check = all(
        np.isclose(
            np.linalg.norm(chunk["embedding"]),
            1.0,
            atol=1e-5,
        )
        for chunk in embedded_chunks
    )

    print(
        f"Vector normalization: "
        f"{'PASS' if normalization_check else 'FAIL'}"
    )

    if not normalization_check:
        all_passed = False

    # Final summary
    print("\n" + "=" * 60)

    if all_passed:
        print("PASS: All embedding validations passed.")
    else:
        print("FAIL: Some embedding validations failed.")

    assert all_passed, "Embedding validation failed."


if __name__ == "__main__":
    test_embeddings()
