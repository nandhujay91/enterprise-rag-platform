
"""
Real-world RAG evaluation for Amazon UK Customer Support.

Unlike unit tests, these tests use:
- Real PostgreSQL + pgvector retrieval
- Real embedding model
- Real hybrid search
- Real Ollama LLM

These tests require PostgreSQL and Ollama to be running.
"""

import pytest

from src.rag_pipeline import answer_question


# ---------------------------------------------------------
# EVALUATION DATASET
# ---------------------------------------------------------

EVALUATION_CASES = [
    {
        "id": "refund",
        "question": "How long does it take to receive a refund after returning an order?",
        "expected_source": "refund",
    },
    {
        "id": "cancel_order",
        "question": "How can I cancel an order on Amazon UK?",
        "expected_source": "cancel",
    },
    {
        "id": "track_package",
        "question": "How can I track my Amazon delivery?",
        "expected_source": "tracking",
    },
    {
        "id": "late_delivery",
        "question": "What should I do if my Amazon package is late?",
        "expected_source": "late",
    },
    {
        "id": "payment_method",
        "question": "How can I update or change my payment method?",
        "expected_source": "payment",
    },
    {
        "id": "return_policy",
        "question": "What is Amazon UK's return policy?",
        "expected_source": "return",
    },
]


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

TOP_K = 5
RRF_K = 60


def normalize_text(value: str) -> str:
    """Normalize text for simple source-name comparisons."""
    return (
        value.lower()
        .replace("_", " ")
        .replace("-", " ")
        .strip()
    )


# ---------------------------------------------------------
# REAL RAG EVALUATION
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "case",
    EVALUATION_CASES,
    ids=[case["id"] for case in EVALUATION_CASES],
)
def test_real_rag_answer_quality(case):
    """
    Run a real customer question through the complete RAG pipeline.
    """

    result = answer_question(
        question=case["question"],
        top_k=TOP_K,
        rrf_k=RRF_K,
    )

    # 1. Check that an answer was generated.
    answer = result["answer"]

    assert isinstance(answer, str)
    assert answer.strip(), "The generated answer is empty."

    # 2. Check that documents were retrieved.
    retrieved_chunks = result["retrieved_chunks"]

    assert retrieved_chunks, "No documents were retrieved."

    # 3. Check that source references were returned.
    sources = result["sources"]

    assert sources, "No source references were returned."

    # 4. Check source URLs.
    for source in sources:
        assert source.get("source_url", "").startswith("https://")
        assert source.get("document_name")

    # 5. Check whether the expected source category was retrieved.
    expected_source = case["expected_source"]

    retrieved_document_names = [
        normalize_text(chunk.get("document_name", ""))
        for chunk in retrieved_chunks
    ]

    expected_source_found = any(
        expected_source in document_name
        for document_name in retrieved_document_names
    )

    print("\n" + "=" * 70)
    print(f"EVALUATION CASE: {case['id']}")
    print("=" * 70)

    print("\nCUSTOMER QUESTION:")
    print(case["question"])

    print("\nGENERATED ANSWER:")
    print(answer)

    print("\nRETRIEVED DOCUMENTS:")
    for document_name in retrieved_document_names:
        print(f"- {document_name}")

    print("\nSOURCE URLS:")
    for source in sources:
        print(
            f"- {source['document_name']}: "
            f"{source['source_url']}"
        )

    print("\nEXPECTED SOURCE FOUND:", expected_source_found)

    # A missing expected source indicates a retrieval-quality failure.
    assert expected_source_found, (
        f"Expected source containing '{expected_source}' "
        f"was not found for case '{case['id']}'."
    )


# ---------------------------------------------------------
# EVALUATION DATASET VALIDATION
# ---------------------------------------------------------

def test_evaluation_dataset():
    """Check that the evaluation dataset is valid."""

    assert len(EVALUATION_CASES) == 6

    for case in EVALUATION_CASES:
        assert case["id"]
        assert case["question"].strip()
        assert case["expected_source"].strip()
