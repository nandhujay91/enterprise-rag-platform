
from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents


def test_chunk_metadata():

    documents = load_documents()
    chunks = chunk_documents(documents)

    print("\nCHUNK METADATA VALIDATION")
    print("=" * 60)

    all_passed = True

    # Check 1: Chunks were generated
    if not chunks:
        raise AssertionError("No chunks were generated.")

    print(f"\nTotal chunks generated: {len(chunks)}")

    # Check 2: Unique chunk IDs
    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    unique_ids = set(chunk_ids)

    unique_check = len(chunk_ids) == len(unique_ids)

    print(f"Unique chunk IDs: {unique_check}")

    if not unique_check:
        all_passed = False
        print("Duplicate chunk IDs detected.")

    # Check 3: Required metadata fields
    required_fields = [
        "chunk_id",
        "source",
        "file_path",
        "document_name",
        "source_url",
        "category",
        "chunk_index",
        "content",
    ]

    for field in required_fields:

        missing_count = sum(
            1 for chunk in chunks
            if chunk.get(field) is None
            or chunk.get(field) == ""
        )

        passed = missing_count == 0

        print(
            f"{field}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            all_passed = False
            print(f"Missing values: {missing_count}")

    # Check 4: Source filenames belong to loaded documents
    valid_sources = {
        document["source"]
        for document in documents
    }

    invalid_sources = [
        chunk["source"]
        for chunk in chunks
        if chunk["source"] not in valid_sources
    ]

    source_check = len(invalid_sources) == 0

    print(
        f"Valid source filenames: "
        f"{'PASS' if source_check else 'FAIL'}"
    )

    if not source_check:
        all_passed = False

    # Check 5: Chunk index starts at 1 for each document
    index_check = True

    for source in valid_sources:

        source_chunks = [
            chunk for chunk in chunks
            if chunk["source"] == source
        ]

        indexes = [
            chunk["chunk_index"]
            for chunk in source_chunks
        ]

        expected_indexes = list(
            range(1, len(source_chunks) + 1)
        )

        if indexes != expected_indexes:
            index_check = False
            print(f"Invalid chunk indexes: {source}")

    print(
        f"Chunk indexes: "
        f"{'PASS' if index_check else 'FAIL'}"
    )

    if not index_check:
        all_passed = False

    print("\n" + "=" * 60)

    if all_passed:
        print("PASS: All chunk metadata validations passed.")
    else:
        print("FAIL: Some chunk metadata validations failed.")

    assert all_passed, "Chunk metadata validation failed."


if __name__ == "__main__":
    test_chunk_metadata()
