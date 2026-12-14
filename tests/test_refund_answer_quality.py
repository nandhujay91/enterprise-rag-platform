
"""
Refund answer quality checks.

Tests the actual generated answer against expected
information available in the retrieved Amazon documents.
"""

from src.rag_pipeline import answer_question


def test_refund_answer_completeness():

    question = (
        "How long does it take to receive a refund "
        "after returning an order?"
    )

    result = answer_question(
        question=question,
        top_k=5,
        rrf_k=60,
    )

    answer = result["answer"].lower()

    required_information = {
        "return processing period": [
            "14 days",
        ],
        "credit or debit card": [
            "7 business days",
            "seven business days",
        ],
        "gift card": [
            "4 hours",
            "four hours",
        ],
        "pay by bank": [
            "pay by bank",
        ],
    }

    missing_information = []

    for topic, accepted_phrases in required_information.items():

        found = any(
            phrase in answer
            for phrase in accepted_phrases
        )

        if not found:
            missing_information.append(topic)

    print("\nREFUND ANSWER QUALITY REPORT")
    print("-" * 60)

    for topic, accepted_phrases in required_information.items():

        found = any(
            phrase in answer
            for phrase in accepted_phrases
        )

        print(
            f"{topic}: "
            f"{'PASS' if found else 'MISSING'}"
        )

    if missing_information:
        print("\nMissing information:", missing_information)

    assert not missing_information, (
        "Refund answer is incomplete. Missing: "
        + ", ".join(missing_information)
    )

    assert result["sources"], "No source URLs returned."

    print("\nPASS: Refund answer contains all required information.")
