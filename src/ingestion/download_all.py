
"""
Bulk document downloader for the Amazon UK Customer Support RAG Assistant.
"""

from pathlib import Path

import yaml
import requests

from src.ingestion.downloader import download_webpage
from src.utils.logger import get_logger


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_FILE = PROJECT_ROOT / "data" / "source_registry.yaml"

logger = get_logger(__name__)


# ==================================================
# LOAD AND VALIDATE SOURCE REGISTRY
# ==================================================

def load_source_registry() -> dict:
    """
    Load and validate the Amazon source registry.
    """

    logger.info("Loading source registry: %s", REGISTRY_FILE)

    if not REGISTRY_FILE.exists():
        logger.error(
            "Source registry not found: %s",
            REGISTRY_FILE,
        )
        raise FileNotFoundError(
            f"Source registry not found: {REGISTRY_FILE}"
        )

    try:
        with REGISTRY_FILE.open("r", encoding="utf-8") as file:
            registry = yaml.safe_load(file)

    except yaml.YAMLError:
        logger.exception("Unable to parse source registry YAML.")
        raise

    if not isinstance(registry, dict):
        logger.error("Invalid source registry format.")
        raise ValueError("Invalid source registry format.")

    required_fields = ["company", "marketplace", "documents"]

    for field in required_fields:
        if field not in registry:
            logger.error(
                "Missing required registry field: %s",
                field,
            )
            raise ValueError(
                f"Missing required registry field: {field}"
            )

    documents = registry["documents"]

    if not isinstance(documents, list) or not documents:
        logger.error("No documents found in source registry.")
        raise ValueError("No documents found in source registry.")

    for index, document in enumerate(documents, start=1):

        if not isinstance(document, dict):
            logger.error(
                "Invalid document entry at position %s.",
                index,
            )
            raise ValueError(
                f"Invalid document entry at position {index}."
            )

        for field in ["name", "filename", "url"]:
            if not document.get(field):
                logger.error(
                    "Missing '%s' in document entry %s.",
                    field,
                    index,
                )
                raise ValueError(
                    f"Missing '{field}' in document entry {index}."
                )

    logger.info(
        "Source registry validated successfully. Documents: %s",
        len(documents),
    )

    return registry


# ==================================================
# DOWNLOAD ALL DOCUMENTS
# ==================================================

def download_all_documents() -> dict:
    """
    Download all registered Amazon UK documents.

    Individual download failures do not stop the
    remaining documents from being processed.
    """

    logger.info("Starting bulk document ingestion.")

    registry = load_source_registry()

    documents = registry["documents"]

    print("\nAMAZON DOCUMENT INGESTION")
    print("=" * 60)

    print(f"Company: {registry['company']}")
    print(f"Marketplace: {registry['marketplace']}")
    print(f"Total registered documents: {len(documents)}")

    logger.info(
        "Ingestion details | Company: %s | Marketplace: %s | Total documents: %s",
        registry["company"],
        registry["marketplace"],
        len(documents),
    )

    successful = []
    failed = []

    for document in documents:

        name = document["name"]
        filename = document["filename"]
        url = document["url"]

        print(f"\nDownloading: {name}")

        logger.info(
            "Processing document: %s | Filename: %s",
            name,
            filename,
        )

        try:
            output_file = download_webpage(
                url=url,
                filename=filename,
            )

            successful.append({
                "name": name,
                "filename": filename,
                "path": str(output_file),
            })

            logger.info(
                "Document download completed: %s",
                filename,
            )

        except (
            requests.RequestException,
            ValueError,
            OSError,
        ) as error:

            failed.append({
                "name": name,
                "filename": filename,
                "error": str(error),
            })

            logger.exception(
                "Document download failed: %s",
                filename,
            )

            print(f"Download failed: {error}")

    # ==================================================
    # DOWNLOAD SUMMARY
    # ==================================================

    total = len(documents)
    success_count = len(successful)
    failed_count = len(failed)

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)

    print(f"Total documents: {total}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")

    logger.info(
        "Download summary | Total: %s | Successful: %s | Failed: %s",
        total,
        success_count,
        failed_count,
    )

    if successful:
        print("\nSuccessfully downloaded:")

        for document in successful:
            print(f"- {document['filename']}")

    if failed:
        print("\nFailed documents:")

        for document in failed:
            print(
                f"- {document['filename']}: {document['error']}"
            )

        logger.warning(
            "Bulk ingestion completed with %s failed document(s).",
            failed_count,
        )

    else:
        print("\nAll documents downloaded successfully.")

        logger.info(
            "All registered documents downloaded successfully."
        )

    result = {
        "total": total,
        "successful": successful,
        "failed": failed,
    }

    return result


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    try:
        result = download_all_documents()

        if result["failed"]:
            raise SystemExit(1)

    except (
        FileNotFoundError,
        ValueError,
        yaml.YAMLError,
    ):
        logger.exception(
            "Ingestion configuration error."
        )
        raise SystemExit(1)
