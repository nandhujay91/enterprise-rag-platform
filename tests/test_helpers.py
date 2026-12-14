
import pytest

from src.utils.helpers import (
    ensure_directory,
    get_project_root,
    read_text_file,
    validate_non_empty_string,
    write_text_file,
)


def test_get_project_root():
    root = get_project_root()

    assert root.exists()
    assert (root / "src").is_dir()


def test_ensure_directory(tmp_path):
    directory = tmp_path / "new_folder"

    result = ensure_directory(directory)

    assert result.exists()
    assert result.is_dir()


def test_ensure_directory_is_repeatable(tmp_path):
    directory = tmp_path / "repeat_folder"

    ensure_directory(directory)
    result = ensure_directory(directory)

    assert result.is_dir()


def test_write_and_read_text_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    content = "Enterprise RAG Assistant test"

    written_path = write_text_file(file_path, content)
    result = read_text_file(written_path)

    assert written_path.exists()
    assert result == content


def test_read_missing_file_raises_error(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        read_text_file(file_path)


def test_validate_non_empty_string():
    result = validate_non_empty_string("  refund question  ")

    assert result == "refund question"


def test_validate_empty_string():
    with pytest.raises(ValueError):
        validate_non_empty_string("   ")


def test_validate_non_string():
    with pytest.raises(TypeError):
        validate_non_empty_string(123)


def test_validate_custom_field_name():
    with pytest.raises(ValueError, match="customer question"):
        validate_non_empty_string(
            "",
            field_name="customer question",
        )
