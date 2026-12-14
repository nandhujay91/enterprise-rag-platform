
import pytest

from src.retrieval.retriever import (
    calculate_chunk_relevance_score,
    filter_chunks_by_relevance,
    filter_documents_by_intent,
    filter_relevant_chunks,
    identify_question_intent,
)


def make_chunk(chunk_id, document_name, content):
    return {
        "chunk_id": chunk_id,
        "document_name": document_name,
        "content": content,
        "category": "test",
        "source_url": "https://example.com",
        "rrf_score": 0.01,
    }


# ==================================================
# INTENT TESTS
# ==================================================

@pytest.mark.parametrize(
    "question, expected_intent",
    [
        ("How do I get my money back?", "refund"),
        ("What should I do if my delivery is late?", "late_delivery"),
        ("How can I track my package?", "tracking"),
        ("How can I cancel my order?", "cancellation"),
        ("What is the return policy?", "return"),
        ("How do I update my payment method?", "payment"),
    ],
)
def test_question_intent(question, expected_intent):
    assert identify_question_intent(question) == expected_intent


# ==================================================
# RELEVANCE SCORE TESTS
# ==================================================

def test_refund_chunk_has_relevant_score():
    content = """
    Refund processing time:
    Credit card or debit card refunds may take
    up to seven business days.
    Gift card refunds take two to four hours.
    """

    score = calculate_chunk_relevance_score(
        "refund",
        content,
    )

    assert score >= 3


def test_unrelated_return_postage_chunk_has_low_score():
    content = """
    Amazon provides different return methods.
    Return postage costs start at a certain amount.
    Customers can use drop-off services.
    """

    score = calculate_chunk_relevance_score(
        "refund",
        content,
    )

    assert score < 2


def test_returns_policy_refund_timeline_is_relevant():
    content = """
    We will issue a refund within a maximum of 14 days.
    Your bank account or credit card statement
    may show the refund within seven business days.
    Amazon Gift Card refunds may take up to four hours.
    """

    score = calculate_chunk_relevance_score(
        "refund",
        content,
    )

    assert score >= 3


# ==================================================
# DOCUMENT FILTER TESTS
# ==================================================

def test_document_filter_keeps_refund_documents():
    question = "How do I get my money back?"

    chunks = [
        make_chunk(
            "refund_1",
            "refunds",
            "Refund processing information.",
        ),
        make_chunk(
            "return_1",
            "returns policy",
            "Return information.",
        ),
        make_chunk(
            "tracking_1",
            "tracking your package",
            "Tracking information.",
        ),
    ]

    results = filter_documents_by_intent(
        question,
        chunks,
    )

    assert len(results) == 2

    assert {
        chunk["document_name"]
        for chunk in results
    } == {
        "refunds",
        "returns policy",
    }


# ==================================================
# CHUNK FILTER TESTS
# ==================================================

def test_chunk_filter_removes_unrelated_refund_chunks():
    question = "How do I get my money back?"

    chunks = [
        make_chunk(
            "refund_1",
            "refunds",
            """
            Refund processing time.
            Credit card refunds may take seven business days.
            Gift card refunds take two to four hours.
            """,
        ),
        make_chunk(
            "refund_2",
            "returns policy",
            """
            Return postage costs.
            Customers can use drop-off locations.
            """,
        ),
    ]

    results = filter_chunks_by_relevance(
        question,
        chunks,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "refund_1"


def test_chunk_filter_preserves_original_results_if_none_match():
    question = "How do I get my money back?"

    chunks = [
        make_chunk(
            "chunk_1",
            "refunds",
            "Information about contacting customer services.",
        ),
    ]

    results = filter_chunks_by_relevance(
        question,
        chunks,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_1"


def test_complete_filter_preserves_important_refund_chunks():
    question = "How do I get my money back after returning an order?"

    chunks = [
        make_chunk(
            "refund_1",
            "refunds",
            """
            Refund processing time.
            Credit card and debit card refunds may take
            up to seven business days.
            Gift card refunds take two to four hours.
            Pay by Bank refunds appear within minutes.
            """,
        ),
        make_chunk(
            "refund_2",
            "returns policy",
            """
            We will issue a refund within a maximum of 14 days.
            Your bank account or credit card statement
            may show the refund within seven business days.
            Amazon Gift Card refunds may take up to four hours.
            """,
        ),
        make_chunk(
            "refund_3",
            "returns policy",
            """
            Return postage costs depend on the return method.
            Customers can use drop-off locations.
            """,
        ),
        make_chunk(
            "tracking_1",
            "tracking your package",
            """
            Track your package using Your Orders.
            """,
        ),
    ]

    results = filter_relevant_chunks(
        question,
        chunks,
    )

    result_ids = {
        chunk["chunk_id"]
        for chunk in results
    }

    assert "refund_1" in result_ids
    assert "refund_2" in result_ids
    assert "refund_3" not in result_ids
    assert "tracking_1" not in result_ids


# ==================================================
# VALIDATION TESTS
# ==================================================

def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        filter_relevant_chunks("", [])


def test_empty_chunk_list_returns_empty():
    assert filter_relevant_chunks(
        "How do I get my money back?",
        [],
    ) == []


def test_invalid_minimum_score_is_rejected():
    with pytest.raises(ValueError):
        filter_chunks_by_relevance(
            "How do I get my money back?",
            [],
            min_score=0,
        )
