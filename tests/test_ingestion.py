
from src.ingestion.loader import load_documents


def main():
    documents = load_documents()

    print(f"\nTotal documents loaded: {len(documents)}\n")

    for document in documents:
        source = document["source"]
        content = document["content"]

        print(f"Source: {source}")
        print(f"Characters: {len(content)}")
        print(f"Empty: {not bool(content.strip())}")
        print("-" * 40)

def check_content_quality():
    documents = load_documents()

    for document in documents:
        content = document["content"]

        print(f"\nSource: {document['source']}")
        print(f"Preview: {content[:500]}")
        print("-" * 60)


def check_duplicate_lines():
    documents = load_documents()

    for document in documents:
        lines = [
            line.strip()
            for line in document["content"].splitlines()
            if line.strip()
        ]

        unique_lines = set(lines)
        duplicate_count = len(lines) - len(unique_lines)

        print(
            f"{document['source']} | "
            f"Total lines: {len(lines)} | "
            f"Duplicate lines: {duplicate_count}"
        )

if __name__ == "__main__":
    main()
    check_content_quality()
    check_duplicate_lines()



