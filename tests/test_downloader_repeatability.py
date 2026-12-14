
from src.ingestion.downloader import download_webpage


def test_repeat_download():

    filename = "repeatability_test.html"

    url = (
        "https://digprjsurvey.amazon.co.uk/"
        "csad/help/node/GSD587LKW72HKU2V"
    )

    downloaded_file = None

    try:
        print("\nTEST 1: First download")

        first_file = download_webpage(url, filename)
        downloaded_file = first_file

        first_size = first_file.stat().st_size

        print(f"First download size: {first_size} bytes")

        print("\nTEST 2: Second download")

        second_file = download_webpage(url, filename)

        second_size = second_file.stat().st_size

        print(f"Second download size: {second_size} bytes")

        assert first_file == second_file
        assert first_size > 0
        assert second_size > 0

        print("\nPASS: Repeat download completed successfully.")
        print("Both downloads use the same file path.")

    finally:
        # Always remove the temporary test file.
        if downloaded_file is not None and downloaded_file.exists():
            downloaded_file.unlink()
            print("\nTemporary test file cleaned up.")


if __name__ == "__main__":
    test_repeat_download()
