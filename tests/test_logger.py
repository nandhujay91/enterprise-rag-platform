
from src.utils.logger import get_logger, LOG_FILE


def test_logger_creation():
    logger = get_logger("test_logger")
    assert logger.name == "test_logger"
    assert logger.level == 20


def test_logger_has_handlers():
    logger = get_logger("test_logger_handlers")
    assert len(logger.handlers) == 2


def test_logger_writes_to_file():
    logger = get_logger("test_file_logger")

    test_message = "RAG logger test successful"
    logger.info(test_message)

    assert LOG_FILE.exists()

    content = LOG_FILE.read_text(encoding="utf-8")
    assert test_message in content


def test_log_directory_exists():
    assert LOG_FILE.parent.exists()
    assert LOG_FILE.parent.is_dir()
