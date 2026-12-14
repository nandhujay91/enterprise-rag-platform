
"""
Unit tests for the RAG answer-validation layer.

These tests verify:
- Refund fact extraction from retrieved documents.
- Detection of missing facts.
- Completion of incomplete answers.
- No unsupported information is added.
- Non-refund questions bypass refund validation.
"""

import pytest

from src.rag_pipeline import (
    extract_supported_refund_facts,
    validate_answer_completeness,
    validate_and_complete_answer,
)


# ==================================================
# TEST DATA
# ==================================================

REFUND_CHUNKS = [
    {
        "document_name": "Refunds",
        "chunk_id": "refunds.html_1",
        "source_url": "https://example.com/refunds",
        "content": """
        After returning your item, it may take up to 14 days
        for Amazon to receive and process it.

        Credit card or debit card refunds may take up to
        seven business days after Amazon issues the refund.

        Amazon Gift Card refunds may take two to four hours.
        """,
    },
    {
        "document_name": "Refunds",
        "chunk_id": "refunds.html_2",
        "source_url": "https://example.com/refunds",
        "content": """
        Pay by Bank refunds appear minutes after Amazon
        receives and confirms your return.
        """,
    },
]


# ==================================================
# TEST 1: EXTRACT SUPPORTED REFUND FACTS
# ==================================================

def test_extract_supported_refund_facts():

    facts = extract_supported_refund_facts(
        REFUND_CHUNKS
    )

    expected_facts = {
        "return_processing",
        "card_refund",
        "gift_card",
        "pay_by_bank",
    }

    assert set(facts.keys()) == expected_facts


# ==================================================
# TEST 2: DETECT MISSING REFUND FACTS
# ==================================================

def test_detect_missing_refund_facts():

    facts = extract_supported_refund_facts(
        REFUND_CHUNKS
    )

    incomplete_answer = """
    Credit or debit card refunds may take up to
    seven business days.

    Amazon.co.uk Gift Card refunds take two to four hours.
    """

    completed_answer, missing_facts = (
        validate_answer_completeness(
            answer=incomplete_answer,
            supported_facts=facts,
        )
    )

    assert "return_processing" in missing_facts
    assert "pay_by_bank" in missing_facts

    assert "14 days" in completed_answer
    assert "Pay by Bank" in completed_answer


# ==================================================
# TEST 3: COMPLETE ANSWER NEEDS NO ADDITIONS
# ==================================================

def test_complete_answer_needs_no_additions():

    facts = extract_supported_refund_facts(
        REFUND_CHUNKS
    )

    complete_answer = """
    Returned item processing may take up to 14 days.

    Credit or debit card refunds may take seven business days.

    Amazon Gift Card refunds take two to four hours.

    Pay by Bank refunds appear within minutes.
    """

    result, missing_facts = validate_answer_completeness(
        answer=complete_answer,
        supported_facts=facts,
    )

    assert result == complete_answer
    assert missing_facts == []


# ==================================================
# TEST 4: NO UNSUPPORTED FACTS ARE ADDED
# ==================================================

def test_no_unsupported_refund_facts_are_added():

    answer = "Please check Your Returns for your refund status."

    completed_answer, missing_facts = (
        validate_answer_completeness(
            answer=answer,
            supported_facts={},
        )
    )

    assert completed_answer == answer
    assert missing_facts == []


# ==================================================
# TEST 5: NON-REFUND QUESTION BYPASSES VALIDATION
# ==================================================

def test_non_refund_question_bypasses_validation():

    question = "How can I track my Amazon delivery?"

    answer = "Go to Your Orders to track your package."

    result, report = validate_and_complete_answer(
        question=question,
        answer=answer,
        retrieved_chunks=REFUND_CHUNKS,
    )

    assert result == answer
    assert report["is_refund_question"] is False
    assert report["validation_status"] == "not_applicable"


# ==================================================
# TEST 6: REFUND QUESTION VALIDATION REPORT
# ==================================================

def test_refund_validation_report():

    question = (
        "How long does it take to receive a refund "
        "after returning an order?"
    )

    answer = "Credit card refunds may take seven business days."

    result, report = validate_and_complete_answer(
        question=question,
        answer=answer,
        retrieved_chunks=REFUND_CHUNKS,
    )

    assert report["is_refund_question"] is True

    assert report["validation_status"] == "completed"

    assert "return_processing" in report["missing_facts_added"]

    assert "pay_by_bank" in report["missing_facts_added"]

    assert "14 days" in result
    assert "Pay by Bank" in result
