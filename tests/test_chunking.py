
from src.ingestion.loader import load_documents
from src.chunking.chunker import chunk_documents


def main():
    # Load the seven cleaned Amazon documents
    documents = load_documents()

    print(f"Documents loaded: {len(documents)}")

    # Divide documents into chunks
    chunks = chunk_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    # Display a few chunks
    for chunk in chunks[:3]:
        print("\n------------------------------")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Chunk index: {chunk['chunk_index']}")
        print(f"Content length: {len(chunk['content'])}")
        print(f"Content preview:\n{chunk['content'][:300]}")


if __name__ == "__main__":
    main()
