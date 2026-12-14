
"""
Ollama LLM client for the Amazon UK Customer Support RAG Assistant.

Responsibilities:
- Connect to the local Ollama server.
- Verify the configured model.
- Generate answers using retrieved document context.
- Load generation settings from config.yaml.
- Validate Ollama responses.
- Handle connection and API errors.
- Log important application events.
"""

import os
from typing import Any

import requests
from dotenv import load_dotenv

from src.prompts.prompt_templates import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


# ==================================================
# ENVIRONMENT AND CONFIGURATION
# ==================================================

load_dotenv()

logger = get_logger(__name__)

# Load application configuration once.
APP_CONFIG = load_config()

LLM_CONFIG = APP_CONFIG.get("llm", {})

if not isinstance(LLM_CONFIG, dict):
    logger.error("Invalid LLM configuration format.")

    raise ValueError(
        "Invalid LLM configuration in config.yaml. "
        "Expected a dictionary."
    )


def get_valid_temperature(value: Any) -> float:
    """Validate the configured LLM temperature."""

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        logger.error("Invalid LLM temperature type: %s", type(value).__name__)

        raise ValueError(
            "llm.temperature must be a number."
        )

    temperature = float(value)

    if not 0 <= temperature <= 2:
        logger.error("LLM temperature is outside the valid range.")

        raise ValueError(
            "llm.temperature must be between 0 and 2."
        )

    return temperature


def get_valid_max_tokens(value: Any) -> int:
    """Validate the maximum generated token count."""

    if isinstance(value, bool) or not isinstance(value, int):
        logger.error("Invalid LLM max_tokens type: %s", type(value).__name__)

        raise ValueError(
            "llm.max_tokens must be an integer."
        )

    if value <= 0:
        logger.error("LLM max_tokens must be greater than zero.")

        raise ValueError(
            "llm.max_tokens must be greater than zero."
        )

    return value


# ==================================================
# PROVIDER VALIDATION
# ==================================================

LLM_PROVIDER = LLM_CONFIG.get(
    "provider",
    "ollama",
)

if not isinstance(LLM_PROVIDER, str):
    logger.error("LLM provider must be a string.")

    raise ValueError(
        "llm.provider must be a string."
    )

if LLM_PROVIDER.strip().lower() != "ollama":
    logger.error("Unsupported LLM provider: %s", LLM_PROVIDER)

    raise ValueError(
        f"Unsupported LLM provider: {LLM_PROVIDER}. "
        "This client currently supports Ollama only."
    )


# ==================================================
# OLLAMA CONNECTION SETTINGS
# ==================================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
).strip().rstrip("/")

if not OLLAMA_BASE_URL:
    logger.error("OLLAMA_BASE_URL cannot be empty.")

    raise ValueError(
        "OLLAMA_BASE_URL cannot be empty."
    )


# Environment variable overrides config.yaml model.
DEFAULT_MODEL = LLM_CONFIG.get(
    "default_model",
    "qwen2.5:3b",
)

if not isinstance(DEFAULT_MODEL, str) or not DEFAULT_MODEL.strip():
    logger.error("Invalid default LLM model in config.yaml.")

    raise ValueError(
        "llm.default_model must be a non-empty string."
    )

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    DEFAULT_MODEL,
).strip()

if not OLLAMA_MODEL:
    logger.error("OLLAMA_MODEL cannot be empty.")

    raise ValueError(
        "OLLAMA_MODEL cannot be empty."
    )


# ==================================================
# GENERATION SETTINGS
# ==================================================

TEMPERATURE = get_valid_temperature(
    LLM_CONFIG.get("temperature", 0.1)
)

MAX_TOKENS = get_valid_max_tokens(
    LLM_CONFIG.get("max_tokens", 700)
)

OLLAMA_TIMEOUT = 180


# Other generation settings remain in Python.
OLLAMA_OPTIONS = {
    "temperature": TEMPERATURE,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "num_ctx": 8192,
    "num_predict": MAX_TOKENS,
}


logger.info(
    "LLM configuration loaded | Provider: %s | Model: %s | "
    "Temperature: %s | Max tokens: %s",
    LLM_PROVIDER,
    OLLAMA_MODEL,
    TEMPERATURE,
    MAX_TOKENS,
)


# ==================================================
# CONNECTION CHECK
# ==================================================

def check_ollama_connection() -> bool:
    """Check whether the Ollama server is running."""

    logger.info("Checking Ollama server connection.")

    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=10,
        )

        response.raise_for_status()

        logger.info("Ollama server connection successful.")

        print("Ollama server connection successful.")

        return True

    except requests.exceptions.ConnectionError as exc:

        logger.exception("Cannot connect to Ollama server.")

        raise ConnectionError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        ) from exc

    except requests.exceptions.RequestException as exc:

        logger.exception("Ollama connection check failed.")

        raise RuntimeError(
            f"Ollama connection check failed: {exc}"
        ) from exc


# ==================================================
# MODEL AVAILABILITY CHECK
# ==================================================

def check_model_available() -> bool:
    """Verify that the configured model is downloaded."""

    logger.info(
        "Checking availability of Ollama model: %s",
        OLLAMA_MODEL,
    )

    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=10,
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            model.get("name", "")
            for model in models
        ]

        if OLLAMA_MODEL not in available_models:

            logger.error(
                "Configured Ollama model is not installed: %s",
                OLLAMA_MODEL,
            )

            raise ValueError(
                f"Model '{OLLAMA_MODEL}' is not installed. "
                f"Run: ollama pull {OLLAMA_MODEL}"
            )

        logger.info(
            "Ollama model is available: %s",
            OLLAMA_MODEL,
        )

        print(f"Model available: {OLLAMA_MODEL}")

        return True

    except requests.exceptions.RequestException:

        logger.exception("Unable to retrieve Ollama model list.")

        raise RuntimeError(
            "Unable to check available models. "
            "Verify that the Ollama server is running."
        )

    except (ValueError, KeyError, TypeError) as exc:

        logger.exception("Unable to validate Ollama model list.")

        raise RuntimeError(
            f"Unable to validate Ollama model list: {exc}"
        ) from exc


# ==================================================
# RESPONSE VALIDATION
# ==================================================

def extract_answer(response_data: dict[str, Any]) -> str:
    """
    Extract and validate the generated answer
    from the Ollama API response.
    """

    if not isinstance(response_data, dict):

        logger.error("Ollama returned an invalid response format.")

        raise RuntimeError(
            "Ollama returned an invalid response format."
        )

    message = response_data.get("message")

    if not isinstance(message, dict):

        logger.error("Ollama response does not contain a valid message.")

        raise RuntimeError(
            "Ollama response does not contain a valid message."
        )

    answer = message.get("content")

    if not isinstance(answer, str) or not answer.strip():

        logger.error("Ollama returned an empty answer.")

        raise RuntimeError(
            "Ollama returned an empty answer."
        )

    logger.debug("Ollama response validation successful.")

    return answer.strip()


# ==================================================
# GENERATE ANSWER
# ==================================================

def generate_answer(
    question: str,
    context: str,
) -> str:
    """
    Generate a grounded customer-support answer.

    Args:
        question: Customer question.
        context: Retrieved document content and source URLs.

    Returns:
        Generated answer.
    """

    if not isinstance(question, str) or not question.strip():

        logger.warning("Answer generation rejected: empty question.")

        raise ValueError(
            "Customer question cannot be empty."
        )

    if not isinstance(context, str) or not context.strip():

        logger.warning("Answer generation rejected: empty context.")

        raise ValueError(
            "Retrieved context cannot be empty."
        )

    logger.info(
        "Starting answer generation | Question length: %s | "
        "Context length: %s",
        len(question),
        len(context),
    )

    try:
        # Step 1: Build the complete user prompt.
        user_prompt = build_user_prompt(
            question=question,
            context=context,
        )

        logger.debug(
            "User prompt created. Prompt length: %s",
            len(user_prompt),
        )

        # Step 2: Prepare the Ollama request.
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "stream": False,
            "options": OLLAMA_OPTIONS,
        }

        print("\nSending request to Ollama...")
        print(f"Model: {OLLAMA_MODEL}")
        print(
            f"Context length: {len(context):,} characters"
        )
        print(
            f"Maximum generated tokens: {MAX_TOKENS}"
        )

        logger.info(
            "Sending generation request to Ollama | Model: %s",
            OLLAMA_MODEL,
        )

        # Step 3: Call the local Ollama API.
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT,
        )

        response.raise_for_status()

        logger.info(
            "Ollama generation request completed. HTTP status: %s",
            response.status_code,
        )

        # Step 4: Parse the API response.
        response_data = response.json()

        # Step 5: Validate and extract the answer.
        answer = extract_answer(response_data)

        logger.info(
            "Answer generated successfully | Answer length: %s",
            len(answer),
        )

        print("Answer generated successfully.")

        return answer

    except requests.exceptions.ConnectionError as exc:

        logger.exception("Ollama generation connection failed.")

        raise ConnectionError(
            "Cannot connect to Ollama. "
            "Check that the Ollama server is running."
        ) from exc

    except requests.exceptions.Timeout as exc:

        logger.exception("Ollama generation request timed out.")

        raise TimeoutError(
            "Ollama response timed out. "
            "Try again or increase OLLAMA_TIMEOUT."
        ) from exc

    except requests.exceptions.HTTPError as exc:

        logger.exception("Ollama API returned an HTTP error.")

        raise RuntimeError(
            f"Ollama API returned an HTTP error: {exc}"
        ) from exc

    except requests.exceptions.RequestException as exc:

        logger.exception("Ollama request failed.")

        raise RuntimeError(
            f"Ollama request failed: {exc}"
        ) from exc

    except (ValueError, KeyError, TypeError) as exc:

        logger.exception("Invalid Ollama API response or request data.")

        raise RuntimeError(
            f"Invalid Ollama API response: {exc}"
        ) from exc

    except Exception:

        logger.exception("Unexpected error during answer generation.")
        raise


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    logger.info("Starting standalone Ollama LLM client test.")

    print("\nOLLAMA LLM CLIENT TEST")
    print("=" * 60)

    print("\nCONFIGURATION")
    print("-" * 60)
    print(f"Provider: {LLM_PROVIDER}")
    print(f"Model: {OLLAMA_MODEL}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Maximum tokens: {MAX_TOKENS}")

    # Step 1: Check Ollama server.
    check_ollama_connection()

    # Step 2: Check downloaded model.
    check_model_available()

    # Step 3: Prepare test question and context.
    test_question = (
        "How long does an Amazon UK refund take?"
    )

    test_context = """
    DOCUMENT: Refunds

    Source URL:
    https://digprjsurvey.amazon.co.uk/csad/help/node/GKQNFKFK5CF3C54B

    When you return an item, it may take up to 14 days
    for Amazon to receive and process it.

    Once Amazon issues the refund, payment processing
    may take additional time.

    Amazon.co.uk Gift Card:
    Two to four hours.

    Credit card or debit card:
    Up to seven business days.

    Pay by Bank:
    Refunds appear minutes after Amazon receives
    and confirms the return.
    """

    # Step 4: Generate answer.
    answer = generate_answer(
        question=test_question,
        context=test_context,
    )

    # Step 5: Display result.
    print("\nCUSTOMER QUESTION")
    print("-" * 60)
    print(test_question)

    print("\nGENERATED ANSWER")
    print("-" * 60)
    print(answer)

    logger.info("Standalone Ollama LLM client test completed successfully.")

    print("\nOLLAMA LLM TEST COMPLETED.")
