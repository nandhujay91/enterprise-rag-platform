
"""
Centralized YAML configuration loader.
"""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def load_config() -> dict[str, Any]:
    """
    Load application configuration from config.yaml.
    """

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    try:
        with CONFIG_FILE.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML configuration: {exc}"
        ) from exc

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must contain a YAML mapping."
        )

    return config


def get_config_value(
    key_path: str,
    default: Any = None,
) -> Any:
    """
    Retrieve a nested configuration value.

    Example:
        get_config_value("retrieval.default_top_k")
    """

    config = load_config()

    keys = key_path.split(".")
    value = config

    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default

        value = value[key]

    return value
