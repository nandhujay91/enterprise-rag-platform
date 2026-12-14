
from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents, CHUNK_OVERLAP


def find_actual_overlap(current: str, following: str) -> int:
    """
    Find the number of matching characters
    between the end of one chunk and the start
    of the next chunk.
    """

    max_overlap = min(
        CHUNK_OVERLAP,
        len(current),
        len(following),
    )

    for size in range(max_overlap, 0, -1):

        if current[-size:] == following[:size]:
            return size

    return 0


def inspect_problem_boundary(
    source: str,
    chunk_index: int,
    current: str,
    following: str,
) -> None:
    """
    Display the boundary when overlap is missing.
    """

    print("\nOVERLAP ISSUE DETECTED")
    print("=" * 60)

    print(f"Source: {source}")
    print(f"Chunk pair: {chunk_index} -> {chunk_index + 1}")

    print("\nPREVIOUS CHUNK - LAST 500 CHARACTERS")
    print("-" * 60)
    print(current[-500:])

    print("\nNEXT CHUNK - FIRST 500 CHARACTERS")
    print("-" * 60)
    print(following[:500])

    print("=" * 60)


def test_chunk_boundaries() -> None:

    documents = load_documents()
    chunks = chunk_documents(documents)

    print("\nCHUNK BOUNDARY VALIDATION")
    print("=" * 60)

    total_pairs = 0
    passed_pairs = 0
    failed_pairs = 0

    for document in documents:

        source = document["source"]

        document_chunks = [
            chunk for chunk in chunks
            if chunk["source"] == source
        ]

        for index in range(len(document_chunks) - 1):

            current = document_chunks[index]["content"]
            following = document_chunks[index + 1]["content"]

            overlap_length = find_actual_overlap(
                current,
                following,
            )

            total_pairs += 1

            print(f"\nSource: {source}")
            print(f"Chunk pair: {index + 1} -> {index + 2}")
            print(f"Actual overlap: {overlap_length} characters")

            if overlap_length > 0:
                passed_pairs += 1

            else:
                failed_pairs += 1

                inspect_problem_boundary(
                    source=source,
                    chunk_index=index + 1,
                    current=current,
                    following=following,
                )

    print("\nFINAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total adjacent chunk pairs: {total_pairs}")
    print(f"Pairs with overlap: {passed_pairs}")
    print(f"Pairs without overlap: {failed_pairs}")

    if failed_pairs == 0:
        print("\nPASS: All adjacent chunk pairs have overlap.")

    else:
        print("\nWARNING: Some chunk pairs have no detected overlap.")
        print("Review the boundary previews before changing the splitter.")

    # No return statement.
    # Pytest test functions should return None.


if __name__ == "__main__":
    test_chunk_boundaries()
