
from unittest.mock import patch

import pytest

from src.rag_pipeline import (
    build_context,
    extract_sources,
    answer_question,
)


# ---------------------------------------------------------
# SAMPLE RETRIEVED DOCUMENTS
# ---------------------------------------------------------

SAMPLE_CHUNKS = [
    {
        "chunk_id": "refunds.html_1",
        "document_name": "Refunds",
        "content": "Amazon issues refunds after processing a returned item.",
        "source_url": "https://example.com/refunds",
    },
    {
        "chunk_id": "refunds.html_2",
        "document_name": "Refunds",
        "content": "Credit card refunds may take up to seven business days.",
        "source_url": "https://example.com/refunds",
    },
    {
        "chunk_id": "returns.html_1",
        "document_name": "Returns Policy",
        "content": "Customers can check their return status in Your Orders.",
        "source_url": "https://example.com/returns",
    },
]


# ---------------------------------------------------------
# TEST 1: BUILD CONTEXT
# ---------------------------------------------------------

def test_build_context():
    context = build_context(SAMPLE_CHUNKS)

    assert "Refunds" in context
    assert "Returns Policy" in context
    assert "seven business days" in context
    assert "https://example.com/refunds" in context

    print("\nPASS: Context built correctly.")


# ---------------------------------------------------------
# TEST 2: EMPTY RETRIEVED DOCUMENTS
# ---------------------------------------------------------

def test_build_context_empty():
    with pytest.raises(ValueError):
        build_context([])

    print("\nPASS: Empty context rejected.")


# ---------------------------------------------------------
# TEST 3: EXTRACT SOURCES
# ---------------------------------------------------------

def test_extract_sources():
    sources = extract_sources(SAMPLE_CHUNKS)

    assert len(sources) == 2

    urls = [source["source_url"] for source in sources]

    assert "https://example.com/refunds" in urls
    assert "https://example.com/returns" in urls

    print("\nPASS: Sources extracted without duplicates.")


# ---------------------------------------------------------
# TEST 4: EMPTY QUESTION
# ---------------------------------------------------------

def test_empty_question():
    with pytest.raises(ValueError):
        answer_question("")

    with pytest.raises(ValueError):
        answer_question("   ")

    print("\nPASS: Empty questions rejected.")


# ---------------------------------------------------------
# TEST 5: INVALID TOP_K
# ---------------------------------------------------------

@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        answer_question("How do refunds work?", top_k=top_k)

    print(f"\nPASS: Invalid top_k rejected: {top_k}")


# ---------------------------------------------------------
# TEST 6: INVALID RRF_K
# ---------------------------------------------------------

@pytest.mark.parametrize("rrf_k", [0, -1])
def test_invalid_rrf_k(rrf_k):
    with pytest.raises(ValueError):
        answer_question(
            "How do refunds work?",
            rrf_k=rrf_k,
        )

    print(f"\nPASS: Invalid rrf_k rejected: {rrf_k}")


# ---------------------------------------------------------
# TEST 7: COMPLETE RAG PIPELINE
# ---------------------------------------------------------

@patch("src.rag_pipeline.generate_answer")
@patch("src.rag_pipeline.retrieve_relevant_chunks")
def test_complete_rag_pipeline(
    mock_retrieve,
    mock_generate,
):
    mock_retrieve.return_value = SAMPLE_CHUNKS

    mock_generate.return_value = (
        "Credit card refunds may take up to seven business days."
    )

    result = answer_question(
        question="How long does a refund take?",
        top_k=3,
        rrf_k=60,
    )

    assert result["question"] == "How long does a refund take?"

    assert (
        result["answer"]
        == "Credit card refunds may take up to seven business days."
    )

    assert len(result["sources"]) == 2
    assert len(result["retrieved_chunks"]) == 3

    mock_retrieve.assert_called_once_with(
        question="How long does a refund take?",
        top_k=3,
        rrf_k=60,
    )

    mock_generate.assert_called_once()

    print("\nPASS: Complete RAG pipeline tested successfully.")


# ---------------------------------------------------------
# TEST 8: NO DOCUMENTS FOUND
# ---------------------------------------------------------

@patch("src.rag_pipeline.retrieve_relevant_chunks")
def test_no_documents_found(mock_retrieve):
    mock_retrieve.return_value = []

    result = answer_question(
        question="What is my order status?"
    )

    assert result["sources"] == []
    assert result["retrieved_chunks"] == []
    assert result["answer"]

    print("\nPASS: No-document fallback handled correctly.")
