
"""
Download public webpages for the Amazon UK Customer Support RAG Assistant.
"""

from pathlib import Path
from urllib.parse import urlparse

import requests

from src.utils.logger import get_logger


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "amazon_uk"

REQUEST_TIMEOUT = 30

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RAGDocumentCollector/1.0)"
}

logger = get_logger(__name__)


# ==================================================
# DOWNLOAD WEBPAGE
# ==================================================

def download_webpage(url: str, filename: str) -> Path:
    """
    Download a public webpage and save its original HTML.

    Args:
        url: Original webpage URL.
        filename: Name of the HTML file.

    Returns:
        Path of the successfully saved HTML file.

    Raises:
        ValueError: If URL or filename is invalid.
        requests.RequestException: If the download fails.
    """

    # Step 1: Validate URL.
    parsed_url = urlparse(url)

    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        logger.warning(
            "Invalid URL provided for download."
        )
        raise ValueError(f"Invalid URL: {url}")

    # Step 2: Validate filename.
    if not filename or Path(filename).name != filename:
        logger.warning(
            "Invalid filename provided for webpage download."
        )
        raise ValueError(f"Invalid filename: {filename}")

    if Path(filename).suffix.lower() not in (".html", ".htm"):
        logger.warning(
            "Invalid file extension for download: %s",
            filename,
        )
        raise ValueError(
            "Filename must have an .html or .htm extension."
        )

    # Step 3: Prepare storage directory.
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RAW_DATA_DIR / filename

    logger.info(
        "Starting webpage download: %s",
        filename,
    )

    # Step 4: Download webpage.
    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        # Step 5: Check response content.
        if not response.text.strip():
            logger.warning(
                "Downloaded webpage is empty: %s",
                filename,
            )
            raise ValueError(
                f"Downloaded webpage is empty: {url}"
            )

        # Step 6: Save HTML after successful download.
        output_file.write_text(
            response.text,
            encoding="utf-8",
        )

        logger.info(
            "Webpage downloaded successfully: %s | Saved to: %s",
            filename,
            output_file,
        )

        return output_file

    except requests.RequestException:
        logger.exception(
            "Webpage download failed: %s",
            filename,
        )
        raise

    except OSError:
        logger.exception(
            "Unable to save downloaded webpage: %s",
            filename,
        )
        raise


# ==================================================
# STANDALONE EXECUTION
# ==================================================

if __name__ == "__main__":

    amazon_url = (
        "https://digprjsurvey.amazon.co.uk/"
        "csad/help/node/GSD587LKW72HKU2V"
    )

    try:
        download_webpage(
            url=amazon_url,
            filename="customer_service.html",
        )

    except requests.RequestException:
        logger.exception(
            "Standalone webpage download failed."
        )

    except ValueError:
        logger.exception(
            "Invalid download configuration."
        )
