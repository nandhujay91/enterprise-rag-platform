
from typing import Any

import pytest

from src.retrieval.retriever import retrieve_relevant_chunks


# ==================================================
# RETRIEVAL EVALUATION DATASET
# ==================================================

TEST_CASES = [
    {
        "question": "How do I get my money back after returning an order?",
        "expected_source": "refunds.html",
    },
    {
        "question": "How can I cancel an order on Amazon?",
        "expected_source": "cancel_orders.html",
    },
    {
        "question": "How can I track my Amazon package?",
        "expected_source": "tracking_package.html",
    },
    {
        "question": "What should I do if my Amazon delivery is late?",
        "expected_source": "late_deliveries.html",
    },
    {
        "question": "How do I change or update my payment method?",
        "expected_source": "manage_payment_methods.html",
    },
    {
        "question": "What is Amazon's return policy and how long do I have to return an item?",
        "expected_source": "returns_policy.html",
    },
]


# ==================================================
# EVALUATION CONFIGURATION
# ==================================================

TOP_K = 10
RRF_K = 60


# ==================================================
# SOURCE MATCHING
# ==================================================

def matches_expected_source(
    chunk: dict[str, Any],
    expected_source: str,
) -> bool:
    """
    Check whether a retrieved chunk belongs to
    the expected source document.
    """

    source = str(chunk.get("source", "")).strip()

    chunk_id = str(chunk.get("chunk_id", "")).strip()

    return (
        source == expected_source
        or chunk_id.startswith(f"{expected_source}_")
    )


# ==================================================
# CALCULATE RETRIEVAL METRICS
# ==================================================

def calculate_retrieval_metrics(
    successful_retrievals: int,
    reciprocal_ranks: list[float],
    total_questions: int,
) -> dict[str, float]:
    """
    Calculate Recall@K and Mean Reciprocal Rank.

    Recall@K:
        Proportion of questions for which the expected
        source was found within the top K results.

    MRR:
        Average reciprocal rank of the first relevant result.
    """

    if total_questions < 1:
        raise ValueError("total_questions must be at least 1.")

    if len(reciprocal_ranks) != total_questions:
        raise ValueError(
            "The number of reciprocal ranks must match "
            "the total number of questions."
        )

    if not 0 <= successful_retrievals <= total_questions:
        raise ValueError(
            "successful_retrievals must be between "
            "zero and total_questions."
        )

    recall_at_k = successful_retrievals / total_questions

    mean_reciprocal_rank = (
        sum(reciprocal_ranks) / total_questions
    )

    return {
        "recall_at_k": recall_at_k,
        "mrr": mean_reciprocal_rank,
    }


# ==================================================
# RETRIEVAL EVALUATION FUNCTION
# ==================================================

def evaluate_retrieval() -> dict[str, Any]:
    """
    Evaluate retrieval performance using all six
    customer-support questions.

    Returns:
        Evaluation metrics and individual results.
    """

    total_questions = len(TEST_CASES)

    successful_retrievals = 0
    reciprocal_ranks = []
    evaluation_results = []

    print("\nRETRIEVAL BASELINE EVALUATION")
    print("=" * 70)

    for index, test_case in enumerate(TEST_CASES, start=1):

        question = test_case["question"]
        expected_source = test_case["expected_source"]

        print(f"\nTest {index}/{total_questions}")
        print("-" * 70)

        print(f"Question: {question}")
        print(f"Expected document: {expected_source}")

        retrieved_chunks = retrieve_relevant_chunks(
            question=question,
            top_k=TOP_K,
            rrf_k=RRF_K,
        )

        matching_ranks = [
            rank
            for rank, chunk in enumerate(
                retrieved_chunks,
                start=1,
            )
            if matches_expected_source(
                chunk,
                expected_source,
            )
        ]

        if matching_ranks:

            first_matching_rank = matching_ranks[0]

            successful_retrievals += 1

            reciprocal_rank = 1 / first_matching_rank

            print("\nResult: PASS")
            print(f"First matching rank: {first_matching_rank}")

        else:

            first_matching_rank = None
            reciprocal_rank = 0.0

            print("\nResult: FAIL")
            print("Expected document was not found.")

        reciprocal_ranks.append(reciprocal_rank)

        retrieved_documents = [
            {
                "rank": rank,
                "source": chunk.get("source"),
                "chunk_id": chunk.get("chunk_id"),
            }
            for rank, chunk in enumerate(
                retrieved_chunks,
                start=1,
            )
        ]

        evaluation_results.append(
            {
                "question": question,
                "expected_source": expected_source,
                "passed": bool(matching_ranks),
                "first_matching_rank": first_matching_rank,
                "retrieved_documents": retrieved_documents,
            }
        )

        print("\nRetrieved documents:")

        for result in retrieved_documents:

            print(
                f"{result['rank']}. "
                f"{result['source']} "
                f"| {result['chunk_id']}"
            )

    # ==================================================
    # FINAL METRICS
    # ==================================================

    metrics = calculate_retrieval_metrics(
        successful_retrievals=successful_retrievals,
        reciprocal_ranks=reciprocal_ranks,
        total_questions=total_questions,
    )

    print("\n" + "=" * 70)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 70)

    print(f"Total questions: {total_questions}")

    print(f"Successful retrievals: {successful_retrievals}")

    print(
        f"Failed retrievals: "
        f"{total_questions - successful_retrievals}"
    )

    print(f"Recall@{TOP_K}: {metrics['recall_at_k']:.4f}")

    print(f"MRR: {metrics['mrr']:.4f}")

    print("\nEvaluation completed.")

    return {
        **metrics,
        "total_questions": total_questions,
        "successful_retrievals": successful_retrievals,
        "failed_retrievals": total_questions - successful_retrievals,
        "results": evaluation_results,
    }


# ==================================================
# PYTEST TESTS
# ==================================================

@pytest.mark.parametrize(
    "test_case",
    TEST_CASES,
    ids=[
        "refund",
        "cancellation",
        "tracking",
        "late_delivery",
        "payment_method",
        "returns_policy",
    ],
)
def test_expected_source_is_retrieved(
    test_case: dict[str, str],
) -> None:
    """
    Verify that each customer question retrieves
    its expected source within the top K results.
    """

    retrieved_chunks = retrieve_relevant_chunks(
        question=test_case["question"],
        top_k=TOP_K,
        rrf_k=RRF_K,
    )

    assert retrieved_chunks, (
        f"No chunks retrieved for: {test_case['question']}"
    )

    expected_source = test_case["expected_source"]

    assert any(
        matches_expected_source(chunk, expected_source)
        for chunk in retrieved_chunks
    ), (
        f"Expected source '{expected_source}' was not found "
        f"for question: {test_case['question']}"
    )


def test_retrieval_metrics_calculation() -> None:
    """
    Verify Recall@K and MRR calculations independently.
    """

    metrics = calculate_retrieval_metrics(
        successful_retrievals=3,
        reciprocal_ranks=[
            1.0,
            0.5,
            0.0,
            1.0,
            0.0,
            0.5,
        ],
        total_questions=6,
    )

    assert metrics["recall_at_k"] == pytest.approx(0.5)

    assert metrics["mrr"] == pytest.approx(0.5)


def test_empty_evaluation_is_rejected() -> None:
    """
    Evaluation metrics must reject an empty dataset.
    """

    with pytest.raises(ValueError):
        calculate_retrieval_metrics(
            successful_retrievals=0,
            reciprocal_ranks=[],
            total_questions=0,
        )


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":
    evaluate_retrieval()
