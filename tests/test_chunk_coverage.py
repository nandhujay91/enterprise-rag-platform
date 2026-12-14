
from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents, CHUNK_OVERLAP


def find_actual_overlap(previous: str, current: str) -> int:
    """Find repeated text between two consecutive chunks."""

    max_overlap = min(
        CHUNK_OVERLAP,
        len(previous),
        len(current),
    )

    for size in range(max_overlap, 0, -1):
        if previous[-size:] == current[:size]:
            return size

    return 0


def normalize_text(text: str) -> str:
    """Remove whitespace differences for comparison."""
    return "".join(text.split())


def reconstruct_document(chunks: list[str]) -> str:
    """Reconstruct original text without duplicating overlaps."""

    if not chunks:
        return ""

    reconstructed = chunks[0]

    for current_chunk in chunks[1:]:
        overlap = find_actual_overlap(
            reconstructed,
            current_chunk,
        )

        reconstructed += current_chunk[overlap:]

    return reconstructed


def test_document_coverage():

    documents = load_documents()
    chunks = chunk_documents(documents)

    print("\nDOCUMENT COVERAGE VALIDATION")
    print("=" * 60)

    all_passed = True

    for document in documents:

        source = document["source"]
        original_content = document["content"]

        document_chunks = [
            chunk["content"]
            for chunk in chunks
            if chunk["source"] == source
        ]

        reconstructed_content = reconstruct_document(
            document_chunks
        )

        original_normalized = normalize_text(original_content)
        reconstructed_normalized = normalize_text(
            reconstructed_content
        )

        passed = (
            original_normalized == reconstructed_normalized
        )

        print(f"\nSource: {source}")
        print(f"Original characters: {len(original_content)}")
        print(f"Chunks generated: {len(document_chunks)}")
        print(f"Reconstructed characters: {len(reconstructed_content)}")
        print(f"Coverage preserved: {passed}")

        if not passed:
            all_passed = False

            print("Original and reconstructed content differ.")
            print(
                "Original normalized length:",
                len(original_normalized),
            )
            print(
                "Reconstructed normalized length:",
                len(reconstructed_normalized),
            )

    print("\n" + "=" * 60)

    if all_passed:
        print("PASS: All original document text is represented.")
    else:
        print("FAIL: Document coverage validation failed.")

    assert all_passed, "Document coverage validation failed."


if __name__ == "__main__":
    test_document_coverage()
