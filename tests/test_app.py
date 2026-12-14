
"""
Integration tests for the Amazon UK Customer Support RAG Assistant API.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


# ==================================================
# ROOT AND HEALTH ENDPOINT TESTS
# ==================================================

def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert data["documentation"] == "/docs"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "Amazon UK Customer Support RAG Assistant"


# ==================================================
# CHAT ENDPOINT TESTS
# ==================================================

@pytest.mark.parametrize(
    "question",
    [
        "How do I get a refund?",
        "What is Amazon's return policy?",
        "How can I cancel my order?",
        "How can I track my package?",
        "What should I do if my delivery is late?",
        "How do I update my payment method?",
    ],
)
@patch("src.api.routes.answer_question")
def test_chat_endpoint_customer_scenarios(
    mock_answer_question,
    question,
):
    mock_answer_question.return_value = {
        "question": question,
        "answer": "This is a test customer support answer.",
        "sources": [
            {
                "document_name": "refunds.html",
                "source_url": "https://www.amazon.co.uk/gp/help/customer/display.html",
            }
        ],
        "answer_validation": {
            "status": "passed",
            "missing_facts": [],
        },
        "retrieved_chunks": [
            {"content": "Test retrieved content"}
        ],
    }

    response = client.post(
        "/api/v1/chat",
        json={"question": question},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == question
    assert data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_name"] == "refunds.html"
    assert data["sources"][0]["source_url"].startswith("https://")
    assert data["retrieved_chunk_count"] == 1
    assert data["answer_validation"]["status"] == "passed"

    mock_answer_question.assert_called_once()


# ==================================================
# REQUEST VALIDATION TESTS
# ==================================================

def test_empty_question_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_question_below_minimum_length_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={"question": "Hi"},
    )

    assert response.status_code == 422


def test_question_above_maximum_length_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={"question": "A" * 1001},
    )

    assert response.status_code == 422


def test_invalid_top_k_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "How do I get a refund?",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_top_k_above_maximum_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "How do I get a refund?",
            "top_k": 21,
        },
    )

    assert response.status_code == 422


def test_invalid_rrf_k_is_rejected():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "How do I get a refund?",
            "rrf_k": 0,
        },
    )

    assert response.status_code == 422


# ==================================================
# ERROR HANDLING TESTS
# ==================================================

@patch("src.api.routes.answer_question")
def test_value_error_returns_400(mock_answer_question):
    mock_answer_question.side_effect = ValueError(
        "Invalid customer question"
    )

    response = client.post(
        "/api/v1/chat",
        json={"question": "How do I get a refund?"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid customer question"


@patch("src.api.routes.answer_question")
def test_unexpected_error_returns_500(mock_answer_question):
    mock_answer_question.side_effect = RuntimeError(
        "Internal test error"
    )

    response = client.post(
        "/api/v1/chat",
        json={"question": "How do I get a refund?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The customer support service could not process your request."
    )
