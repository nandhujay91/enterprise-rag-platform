
import json
import logging
from pathlib import Path
from typing import Any, Callable

from src.retrieval.retriever import (
    DEFAULT_RRF_K,
    retrieve_relevant_chunks,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "ground_truth.json"
)

DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_metrics_report.json"
)


def validate_positive_integer(value: int, name: str) -> None:
    """Validate a positive integer setting."""

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer.")


def load_ground_truth(
    file_path: str | Path = DEFAULT_GROUND_TRUTH_PATH,
) -> dict[str, Any]:
    """Load and validate the manually labelled evaluation dataset."""

    path = Path(file_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {path}"
        )

    try:
        dataset = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in ground-truth file: {exc}"
        ) from exc

    if not isinstance(dataset, dict):
        raise ValueError("Ground-truth dataset must be a JSON object.")

    cases = dataset.get("evaluation_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "Ground-truth dataset must contain a non-empty "
            "'evaluation_cases' list."
        )

    seen_case_ids = set()

    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(
                f"Evaluation case {index} must be an object."
            )

        case_id = case.get("id")
        question = case.get("question")
        relevant_ids = case.get("relevant_chunk_ids")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Evaluation case {index} has an invalid id."
            )

        if case_id in seen_case_ids:
            raise ValueError(
                f"Duplicate evaluation case id: {case_id}"
            )

        seen_case_ids.add(case_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Evaluation case '{case_id}' has an invalid question."
            )

        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(
                f"Evaluation case '{case_id}' must have at least "
                "one relevant chunk ID."
            )

        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in relevant_ids
        ):
            raise ValueError(
                f"Evaluation case '{case_id}' contains an invalid "
                "relevant chunk ID."
            )

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Evaluation case '{case_id}' contains duplicate "
                "relevant chunk IDs."
            )

    return dataset


def extract_chunk_ids(
    retrieved_chunks: list[dict[str, Any]],
) -> list[str]:
    """Extract unique chunk IDs while preserving retrieval order."""

    if not isinstance(retrieved_chunks, list):
        raise ValueError("Retrieved chunks must be a list.")

    chunk_ids = []
    seen_ids = set()

    for index, chunk in enumerate(retrieved_chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError(
                f"Retrieved result {index} must be a dictionary."
            )

        chunk_id = chunk.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"Retrieved result {index} has no valid chunk_id."
            )

        if chunk_id not in seen_ids:
            chunk_ids.append(chunk_id)
            seen_ids.add(chunk_id)

    return chunk_ids


def calculate_precision_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
    k: int = 5,
) -> float:
    """
    Precision@K = relevant retrieved chunks / retrieved chunks in top K.
    """

    validate_positive_integer(k, "k")

    if not relevant_chunk_ids:
        raise ValueError(
            "relevant_chunk_ids cannot be empty."
        )

    top_k_ids = retrieved_chunk_ids[:k]

    if not top_k_ids:
        return 0.0

    relevant_set = set(relevant_chunk_ids)

    relevant_retrieved = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_set
    )

    return relevant_retrieved / len(top_k_ids)


def calculate_recall_at_k(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
    k: int = 5,
) -> float:
    """
    Recall@K = relevant retrieved chunks / all relevant chunks.
    """

    validate_positive_integer(k, "k")

    if not relevant_chunk_ids:
        raise ValueError(
            "relevant_chunk_ids cannot be empty."
        )

    top_k_ids = retrieved_chunk_ids[:k]
    relevant_set = set(relevant_chunk_ids)

    relevant_retrieved = sum(
        1 for chunk_id in top_k_ids
        if chunk_id in relevant_set
    )

    return relevant_retrieved / len(relevant_set)


def evaluate_single_case(
    case: dict[str, Any],
    k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    retriever: Callable[..., list[dict[str, Any]]] = retrieve_relevant_chunks,
) -> dict[str, Any]:
    """Retrieve chunks and calculate metrics for one question."""

    validate_positive_integer(k, "k")
    validate_positive_integer(rrf_k, "rrf_k")

    question = case["question"]
    relevant_chunk_ids = case["relevant_chunk_ids"]

    retrieved_chunks = retriever(
        question=question,
        top_k=k,
        rrf_k=rrf_k,
    )

    retrieved_chunk_ids = extract_chunk_ids(retrieved_chunks)

    relevant_set = set(relevant_chunk_ids)
    retrieved_set = set(retrieved_chunk_ids)

    matched_chunk_ids = [
        chunk_id
        for chunk_id in retrieved_chunk_ids
        if chunk_id in relevant_set
    ]

    precision = calculate_precision_at_k(
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=relevant_chunk_ids,
        k=k,
    )

    recall = calculate_recall_at_k(
        retrieved_chunk_ids=retrieved_chunk_ids,
        relevant_chunk_ids=relevant_chunk_ids,
        k=k,
    )

    return {
        "case_id": case["id"],
        "question": question,
        "retrieved_chunk_ids": retrieved_chunk_ids[:k],
        "relevant_chunk_ids": relevant_chunk_ids,
        "matched_chunk_ids": matched_chunk_ids,
        "retrieved_count": len(retrieved_chunk_ids[:k]),
        "relevant_count": len(relevant_chunk_ids),
        "matched_count": len(matched_chunk_ids),
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
    }


def evaluate_dataset(
    dataset: dict[str, Any],
    k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    retriever: Callable[..., list[dict[str, Any]]] = retrieve_relevant_chunks,
) -> dict[str, Any]:
    """Evaluate every question and calculate macro-average metrics."""

    validate_positive_integer(k, "k")
    validate_positive_integer(rrf_k, "rrf_k")

    cases = dataset["evaluation_cases"]
    results = []

    for index, case in enumerate(cases, start=1):
        logger.info(
            "Evaluating case %s/%s | Case ID: %s",
            index,
            len(cases),
            case["id"],
        )

        result = evaluate_single_case(
            case=case,
            k=k,
            rrf_k=rrf_k,
            retriever=retriever,
        )

        results.append(result)

        logger.info(
            "Evaluation completed | Case: %s | Precision@%s: %.4f | "
            "Recall@%s: %.4f",
            case["id"],
            k,
            result["precision_at_k"],
            k,
            result["recall_at_k"],
        )

    average_precision = sum(
        result["precision_at_k"] for result in results
    ) / len(results)

    average_recall = sum(
        result["recall_at_k"] for result in results
    ) / len(results)

    return {
        "dataset_name": dataset.get("dataset_name", "Unknown"),
        "dataset_version": dataset.get("dataset_version", "Unknown"),
        "k": k,
        "rrf_k": rrf_k,
        "total_evaluation_cases": len(results),
        "average_precision_at_k": round(average_precision, 4),
        "average_recall_at_k": round(average_recall, 4),
        "evaluation_results": results,
    }


def save_evaluation_report(
    report: dict[str, Any],
    file_path: str | Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Save evaluation metrics as a JSON report."""

    path = Path(file_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Evaluation report saved: %s", path)

    return path


def print_evaluation_report(report: dict[str, Any]) -> None:
    """Print a readable evaluation summary."""

    k = report["k"]

    print("\n" + "=" * 78)
    print("AMAZON UK RAG RETRIEVAL EVALUATION")
    print("=" * 78)

    print(f"Dataset: {report['dataset_name']}")
    print(f"Evaluation questions: {report['total_evaluation_cases']}")
    print(f"Evaluation metric: Precision@{k} and Recall@{k}")
    print(f"RRF constant: {report['rrf_k']}")

    print("\nPER-QUESTION RESULTS")
    print("-" * 78)

    header = (
        f"{'Case ID':<20}"
        f"{'Retrieved':>10}"
        f"{'Matched':>10}"
        f"{'Precision':>13}"
        f"{'Recall':>13}"
    )

    print(header)
    print("-" * 78)

    for result in report["evaluation_results"]:
        print(
            f"{result['case_id']:<20}"
            f"{result['retrieved_count']:>10}"
            f"{result['matched_count']:>10}"
            f"{result['precision_at_k']:>13.4f}"
            f"{result['recall_at_k']:>13.4f}"
        )

    print("-" * 78)
    print(
        f"{'AVERAGE':<20}"
        f"{'':>10}"
        f"{'':>10}"
        f"{report['average_precision_at_k']:>13.4f}"
        f"{report['average_recall_at_k']:>13.4f}"
    )

    print("=" * 78)


def run_evaluation() -> dict[str, Any]:
    """Load the dataset, run retrieval evaluation and save the report."""

    logger.info("Starting RAG retrieval evaluation.")

    dataset = load_ground_truth()

    report = evaluate_dataset(
        dataset=dataset,
        k=dataset.get("top_k", 5),
        rrf_k=DEFAULT_RRF_K,
    )

    print_evaluation_report(report)

    report_path = save_evaluation_report(report)

    print(f"\nEvaluation report saved to: {report_path}")

    logger.info("RAG retrieval evaluation completed successfully.")

    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    run_evaluation()
