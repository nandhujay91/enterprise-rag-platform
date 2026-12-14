
"""
Document loader for the Amazon UK Customer Support RAG Assistant.

Responsibilities:
- Load source metadata from the YAML registry.
- Read HTML and TXT documents.
- Extract readable text.
- Clean extracted content.
- Attach source metadata.
- Log document loading operations.
"""

from pathlib import Path
from typing import Any
import re

import yaml
from bs4 import BeautifulSoup

from src.utils.logger import get_logger


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "amazon_uk"

REGISTRY_FILE = PROJECT_ROOT / "data" / "source_registry.yaml"

logger = get_logger(__name__)


# ==================================================
# LOAD SOURCE METADATA
# ==================================================

def load_source_metadata() -> dict[str, dict[str, Any]]:
    """
    Load original Amazon document metadata from YAML.

    Returns:
        Dictionary indexed by document filename.
    """

    logger.info(
        "Loading source metadata from: %s",
        REGISTRY_FILE,
    )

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
        logger.exception(
            "Unable to parse source registry YAML."
        )
        raise

    if not isinstance(registry, dict):
        logger.error("Invalid source registry format.")
        raise ValueError("Invalid source registry format.")

    documents = registry.get("documents")

    if not isinstance(documents, list):
        logger.error(
            "Source registry must contain a documents list."
        )
        raise ValueError(
            "Source registry must contain a documents list."
        )

    metadata = {}

    for document in documents:

        if not isinstance(document, dict):
            logger.warning(
                "Skipping invalid document metadata entry."
            )
            continue

        filename = document.get("filename")

        if not filename:
            logger.warning(
                "Skipping metadata entry without a filename."
            )
            continue

        metadata[filename] = {
            "document_name": document.get("name"),
            "source_url": document.get("url"),
            "category": document.get("name"),
        }

    logger.info(
        "Source metadata loaded successfully. Entries: %s",
        len(metadata),
    )

    return metadata


# ==================================================
# TEXT CLEANING
# ==================================================

def clean_text(text: str) -> str:
    """
    Clean extracted text while preserving meaningful content.
    """

    cleaned_lines = []

    for line in text.splitlines():

        # Normalize whitespace.
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        # Remove known technical metadata.
        if line in {"en_GB", "GB"}:
            continue

        # Remove long technical identifiers.
        if re.fullmatch(r"[A-Za-z0-9_-]{15,}", line):
            continue

        # Remove only consecutive duplicate lines.
        if cleaned_lines and cleaned_lines[-1] == line:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# ==================================================
# LOAD TEXT FILE
# ==================================================

def load_text_file(file_path: Path) -> str:
    """
    Read a plain text document.
    """

    logger.debug(
        "Reading text document: %s",
        file_path.name,
    )

    return file_path.read_text(
        encoding="utf-8",
        errors="replace",
    )


# ==================================================
# LOAD HTML FILE
# ==================================================

def load_html_file(file_path: Path) -> str:
    """
    Extract readable text from an HTML document.
    """

    logger.debug(
        "Extracting text from HTML document: %s",
        file_path.name,
    )

    html_content = file_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove unnecessary HTML elements.
    for element in soup(
        ["script", "style", "noscript", "svg", "iframe"]
    ):
        element.decompose()

    # Extract readable text.
    content = soup.get_text(
        separator="\n",
        strip=True,
    )

    return content


# ==================================================
# LOAD ALL DOCUMENTS
# ==================================================

def load_documents() -> list[dict[str, Any]]:
    """
    Load and clean all supported Amazon documents.

    Each document includes:
        - source
        - file_path
        - document_name
        - source_url
        - category
        - content
    """

    logger.info(
        "Starting document loading from: %s",
        RAW_DATA_DIR,
    )

    if not RAW_DATA_DIR.exists():
        logger.error(
            "Amazon data folder not found: %s",
            RAW_DATA_DIR,
        )
        raise FileNotFoundError(
            f"Amazon data folder not found: {RAW_DATA_DIR}"
        )

    if not RAW_DATA_DIR.is_dir():
        logger.error(
            "Expected a directory: %s",
            RAW_DATA_DIR,
        )
        raise NotADirectoryError(
            f"Expected a directory: {RAW_DATA_DIR}"
        )

    source_metadata = load_source_metadata()

    documents = []

    supported_extensions = {".txt", ".html", ".htm"}

    total_files = 0
    skipped_files = 0
    failed_files = 0

    for file_path in sorted(RAW_DATA_DIR.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            logger.debug(
                "Skipping unsupported file: %s",
                file_path.name,
            )
            continue

        total_files += 1

        logger.info(
            "Loading document: %s",
            file_path.name,
        )

        try:

            # Step 1: Extract raw content.
            if file_path.suffix.lower() == ".txt":
                raw_content = load_text_file(file_path)

            else:
                raw_content = load_html_file(file_path)

            # Step 2: Clean extracted content.
            cleaned_content = clean_text(raw_content)

            # Step 3: Skip empty documents.
            if not cleaned_content.strip():

                skipped_files += 1

                logger.warning(
                    "Skipped empty document: %s",
                    file_path.name,
                )

                continue

            # Step 4: Retrieve source metadata.
            metadata = source_metadata.get(
                file_path.name,
                {},
            )

            if not metadata:
                logger.warning(
                    "Source metadata not found for: %s",
                    file_path.name,
                )

            # Step 5: Build document object.
            document = {
                "source": file_path.name,
                "file_path": str(file_path),
                "document_name": metadata.get("document_name"),
                "source_url": metadata.get("source_url"),
                "category": metadata.get("category"),
                "content": cleaned_content,
            }

            documents.append(document)

            logger.info(
                "Document loaded successfully: %s | Characters: %s",
                file_path.name,
                len(cleaned_content),
            )

        except (OSError, UnicodeError):

            failed_files += 1

            logger.exception(
                "Failed to load document: %s",
                file_path.name,
            )

    # ==================================================
    # LOADING SUMMARY
    # ==================================================

    logger.info(
        (
            "Document loading summary | "
            "Files processed: %s | "
            "Loaded: %s | "
            "Skipped: %s | "
            "Failed: %s"
        ),
        total_files,
        len(documents),
        skipped_files,
        failed_files,
    )

    return documents


# ==================================================
# STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    loaded_documents = load_documents()

    print("\nAMAZON DOCUMENT LOADING SUMMARY")
    print("=" * 60)

    print(f"Documents loaded: {len(loaded_documents)}")

    for document in loaded_documents:

        print(f"\nSource: {document['source']}")
        print(f"Name: {document['document_name']}")
        print(f"Category: {document['category']}")
        print(f"Characters: {len(document['content'])}")
        print(f"Source URL: {document['source_url']}")
