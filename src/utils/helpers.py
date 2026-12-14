
"""
Common reusable helper functions for the Enterprise RAG Assistant.
"""

from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return the root directory of the project."""

    return Path(__file__).resolve().parents[2]


def ensure_directory(directory: str | Path) -> Path:
    """Create a directory if it does not exist."""

    path = Path(directory)

    if not path.is_absolute():
        path = get_project_root() / path

    path.mkdir(parents=True, exist_ok=True)

    return path


def read_text_file(file_path: str | Path) -> str:
    """Read a UTF-8 text file."""

    path = Path(file_path)

    if not path.is_absolute():
        path = get_project_root() / path

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    return path.read_text(encoding="utf-8")


def write_text_file(
    file_path: str | Path,
    content: str,
) -> Path:
    """Write text content to a UTF-8 file."""

    path = Path(file_path)

    if not path.is_absolute():
        path = get_project_root() / path

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

    return path


def validate_non_empty_string(
    value: Any,
    field_name: str = "value",
) -> str:
    """Validate that a value is a non-empty string."""

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")

    cleaned_value = value.strip()

    if not cleaned_value:
        raise ValueError(f"{field_name} cannot be empty.")

    return cleaned_value
