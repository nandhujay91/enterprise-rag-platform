
import pytest
import yaml

from src.utils.config_loader import (
    CONFIG_FILE,
    get_config_value,
    load_config,
)


def test_config_file_exists():
    assert CONFIG_FILE.exists()


def test_load_config_returns_dictionary():
    config = load_config()

    assert isinstance(config, dict)


def test_application_configuration():
    assert get_config_value("application.name") == (
        "Amazon UK Customer Support RAG Assistant"
    )


def test_retrieval_configuration():
    assert get_config_value("retrieval.default_top_k") == 5
    assert get_config_value("retrieval.default_rrf_k") == 60


def test_embedding_configuration():
    assert get_config_value("embeddings.dimensions") == 384


def test_llm_configuration():
    assert get_config_value("llm.provider") == "ollama"
    assert get_config_value("llm.default_model") == "qwen2.5:3b"


def test_missing_configuration_returns_default():
    assert get_config_value("unknown.setting", "fallback") == "fallback"
