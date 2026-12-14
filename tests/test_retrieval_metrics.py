
import pytest

from src.evaluation.metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    evaluate_dataset,
    extract_chunk_ids,
    load_ground_truth,
)


def test_precision_at_5():
    retrieved = ["chunk_1", "chunk_2", "chunk_3", "chunk_4", "chunk_5"]
    relevant = ["chunk_1", "chunk_3"]

    result = calculate_precision_at_k(
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=relevant,
        k=5,
    )

    assert result == 0.4


def test_recall_at_5():
    retrieved = ["chunk_1", "chunk_2", "chunk_3", "chunk_4", "chunk_5"]
    relevant = ["chunk_1", "chunk_3", "chunk_6"]

    result = calculate_recall_at_k(
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=relevant,
        k=5,
    )

    assert result == pytest.approx(2 / 3)


def test_precision_when_no_chunks_retrieved():
    result = calculate_precision_at_k(
        retrieved_chunk_ids=[],
        relevant_chunk_ids=["chunk_1"],
        k=5,
    )

    assert result == 0.0


def test_recall_when_no_chunks_retrieved():
    result = calculate_recall_at_k(
        retrieved_chunk_ids=[],
        relevant_chunk_ids=["chunk_1", "chunk_2"],
        k=5,
    )

    assert result == 0.0


def test_metrics_use_only_top_k():
    retrieved = [
        "wrong_1",
        "wrong_2",
        "wrong_3",
        "wrong_4",
        "wrong_5",
        "relevant_1",
    ]
    relevant = ["relevant_1"]

    precision = calculate_precision_at_k(
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=relevant,
        k=5,
    )

    recall = calculate_recall_at_k(
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=relevant,
        k=5,
    )

    assert precision == 0.0
    assert recall == 0.0


def test_precision_with_fewer_than_k_results():
    retrieved = ["chunk_1", "chunk_2"]
    relevant = ["chunk_1"]

    result = calculate_precision_at_k(
        retrieved_chunk_ids=retrieved,
        relevant_chunk_ids=relevant,
        k=5,
    )

    assert result == 0.5


def test_extract_chunk_ids():
    chunks = [
        {"chunk_id": "chunk_1", "content": "First"},
        {"chunk_id": "chunk_2", "content": "Second"},
        {"chunk_id": "chunk_1", "content": "Duplicate"},
    ]

    result = extract_chunk_ids(chunks)

    assert result == ["chunk_1", "chunk_2"]


def test_extract_chunk_ids_rejects_missing_id():
    chunks = [{"content": "No chunk ID"}]

    with pytest.raises(ValueError):
        extract_chunk_ids(chunks)


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        calculate_precision_at_k(
            retrieved_chunk_ids=["chunk_1"],
            relevant_chunk_ids=["chunk_1"],
            k=0,
        )


def test_empty_ground_truth_relevance_is_rejected():
    with pytest.raises(ValueError):
        calculate_recall_at_k(
            retrieved_chunk_ids=["chunk_1"],
            relevant_chunk_ids=[],
            k=5,
        )


def test_load_ground_truth():
    dataset = load_ground_truth()

    assert len(dataset["evaluation_cases"]) == 6
    assert dataset.get("top_k", 5) == 5


def test_evaluate_dataset_with_mock_retriever():
    dataset = {
        "dataset_name": "Test Dataset",
        "dataset_version": "1.0",
        "evaluation_cases": [
            {
                "id": "test_001",
                "question": "Test question?",
                "relevant_chunk_ids": ["chunk_1", "chunk_2"],
            }
        ],
    }

    def mock_retriever(question, top_k, rrf_k):
        return [
            {"chunk_id": "chunk_1"},
            {"chunk_id": "wrong_chunk"},
        ]

    report = evaluate_dataset(
        dataset=dataset,
        k=5,
        rrf_k=60,
        retriever=mock_retriever,
    )

    assert report["total_evaluation_cases"] == 1
    assert report["average_precision_at_k"] == 0.5
    assert report["average_recall_at_k"] == 0.5

    result = report["evaluation_results"][0]

    assert result["matched_chunk_ids"] == ["chunk_1"]
    assert result["matched_count"] == 1


def test_macro_average_across_questions():
    dataset = {
        "dataset_name": "Test Dataset",
        "dataset_version": "1.0",
        "evaluation_cases": [
            {
                "id": "test_001",
                "question": "First question?",
                "relevant_chunk_ids": ["chunk_1"],
            },
            {
                "id": "test_002",
                "question": "Second question?",
                "relevant_chunk_ids": ["chunk_2"],
            },
        ],
    }

    def mock_retriever(question, top_k, rrf_k):
        if question == "First question?":
            return [{"chunk_id": "chunk_1"}]

        return [{"chunk_id": "wrong_chunk"}]

    report = evaluate_dataset(
        dataset=dataset,
        k=5,
        rrf_k=60,
        retriever=mock_retriever,
    )

    assert report["average_precision_at_k"] == 0.5
    assert report["average_recall_at_k"] == 0.5
