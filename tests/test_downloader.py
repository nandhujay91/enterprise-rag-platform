
import requests

from src.ingestion.downloader import download_webpage


def test_invalid_url():

    print("\nTEST 1: Invalid URL")

    try:
        download_webpage(
            url="invalid-url",
            filename="invalid.html",
        )

    except ValueError as error:
        print("PASS: Invalid URL rejected.")
        print(f"Message: {error}")

    else:
        raise AssertionError("Invalid URL was not rejected.")


def test_http_error():

    print("\nTEST 2: HTTP error")

    try:
        download_webpage(
            url="https://httpbin.org/status/404",
            filename="test_error.html",
        )

    except requests.HTTPError as error:
        print("PASS: HTTP error detected.")
        print(f"Message: {error}")

    else:
        raise AssertionError("HTTP error was not detected.")


if __name__ == "__main__":
    test_invalid_url()
    test_http_error()

    print("\nDownloader error-handling tests completed.")
