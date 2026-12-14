
from pathlib import Path
import yaml

from src.ingestion.loader import load_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_FILE = PROJECT_ROOT / "data" / "source_registry.yaml"


def test_source_metadata():

    documents = load_documents()

    with REGISTRY_FILE.open("r", encoding="utf-8") as file:
        registry = yaml.safe_load(file)

    source_registry = {
        item["filename"]: item
        for item in registry["documents"]
    }

    print("\nSOURCE METADATA VALIDATION")
    print("-" * 60)

    matched = 0

    for document in documents:

        filename = document["source"]
        metadata = source_registry.get(filename)

        if metadata:
            matched += 1
            print(f"Document: {filename}")
            print(f"Name: {metadata['name']}")
            print(f"URL: {metadata['url']}")
            print("Status: MATCHED")
        else:
            print(f"Document: {filename}")
            print("Status: URL NOT FOUND")

        print("-" * 60)

    print(f"Total documents: {len(documents)}")
    print(f"Matched sources: {matched}")
    print(f"Unmatched sources: {len(documents) - matched}")

    assert matched == len(documents), "Some documents have no source URL."


if __name__ == "__main__":
    test_source_metadata()
