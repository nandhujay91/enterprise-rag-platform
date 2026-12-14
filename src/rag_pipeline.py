
"""
End-to-end RAG pipeline for Amazon UK Customer Support.

Pipeline:
1. Receive customer question.
2. Retrieve relevant chunks using hybrid retrieval.
3. Build context with source information.
4. Generate answer using Ollama.
5. Validate answer completeness against retrieved evidence.
6. Add missing relevant facts and remove irrelevant refund facts.
7. Return answer and source references.
8. Log important pipeline events and errors.
"""

from typing import Any

from src.retrieval.retriever import retrieve_relevant_chunks
from src.llm.llm_client import generate_answer
from src.utils.logger import get_logger


# ==================================================
# LOGGER
# ==================================================

logger = get_logger(__name__)


# ==================================================
# CONFIGURATION
# ==================================================

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60

logger.info(
    "RAG pipeline configuration loaded | Top K: %s | RRF K: %s",
    DEFAULT_TOP_K,
    DEFAULT_RRF_K,
)


# ==================================================
# REFUND FACT DEFINITIONS
# ==================================================

REFUND_FACTS = {
    "return_processing": {
        "source_conditions": [
            "14 days",
            "return",
            "receive and process",
        ],
        "answer_conditions": [
            "14 days",
            "return",
        ],
        "sentence": (
            "Returned item processing: It may take up to "
            "14 days for Amazon to receive and process "
            "a returned item."
        ),
    },

    "card_refund": {
        "source_conditions": [
            "seven business days",
        ],
        "source_payment_conditions": [
            "credit card",
            "debit card",
        ],
        "answer_conditions": [
            "business days",
        ],
        "answer_payment_conditions": [
            "credit card",
            "debit card",
        ],
        "sentence": (
            "Credit or debit card: Once Amazon issues "
            "the refund, it may take up to seven business "
            "days for the refund to appear."
        ),
    },

    "gift_card": {
        "source_conditions": [
            "gift card",
        ],
        "source_time_conditions": [
            "two to four hours",
            "4 hours",
        ],
        "answer_conditions": [
            "gift card",
        ],
        "answer_time_conditions": [
            "hours",
        ],
        "sentence": (
            "Amazon.co.uk Gift Card: Refunds may take "
            "two to four hours after the refund is issued."
        ),
    },

    "pay_by_bank": {
        "source_conditions": [
            "pay by bank",
            "minutes",
        ],
        "answer_conditions": [
            "pay by bank",
            "minutes",
        ],
        "sentence": (
            "Pay by Bank: Refunds appear within minutes "
            "after Amazon receives and confirms your return."
        ),
    },
}


# ==================================================
# BUILD RETRIEVED CONTEXT
# ==================================================

def build_context(
    retrieved_chunks: list[dict[str, Any]],
) -> str:
    """
    Build LLM context from retrieved document chunks.

    Each chunk includes its document name, content,
    and original source URL.
    """

    if not retrieved_chunks:
        logger.warning("Cannot build context: no retrieved chunks.")
        raise ValueError("No retrieved chunks available.")

    logger.info(
        "Building LLM context from %s retrieved chunks.",
        len(retrieved_chunks),
    )

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        document_name = chunk.get(
            "document_name",
            "Unknown document",
        )

        chunk_id = chunk.get(
            "chunk_id",
            "Unknown chunk",
        )

        content = chunk.get("content", "")

        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "Skipping empty chunk during context construction: %s",
                chunk_id,
            )
            continue

        source_url = chunk.get("source_url", "")

        if not isinstance(source_url, str):
            source_url = ""

        context_part = f"""
DOCUMENT {index}
Document name: {document_name}
Chunk ID: {chunk_id}

Content:
{content.strip()}

Source URL:
{source_url.strip()}
"""

        context_parts.append(context_part.strip())

    if not context_parts:
        logger.error(
            "Context construction failed: retrieved chunks "
            "contain no usable content."
        )

        raise ValueError(
            "Retrieved chunks contain no usable content."
        )

    context = "\n\n".join(context_parts)

    logger.info(
        "Context built successfully | Documents: %s | Characters: %s",
        len(context_parts),
        len(context),
    )

    return context


# ==================================================
# EXTRACT SOURCE REFERENCES
# ==================================================

def extract_sources(
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Extract unique source documents and URLs."""

    logger.debug(
        "Extracting source references from %s chunks.",
        len(retrieved_chunks),
    )

    sources = []
    seen_urls = set()

    for chunk in retrieved_chunks:

        source_url = chunk.get("source_url", "")

        if not isinstance(source_url, str):
            continue

        source_url = source_url.strip()

        if not source_url or source_url in seen_urls:
            continue

        seen_urls.add(source_url)

        document_name = chunk.get(
            "document_name",
            "Unknown document",
        )

        sources.append({
            "document_name": str(document_name),
            "source_url": source_url,
        })

    logger.info(
        "Source extraction completed | Unique sources: %s",
        len(sources),
    )

    return sources


# ==================================================
# TEXT MATCHING HELPERS
# ==================================================

def contains_all(
    text: str,
    phrases: list[str],
) -> bool:
    """Check whether all required phrases exist in text."""

    normalized_text = text.lower()

    return all(
        phrase.lower() in normalized_text
        for phrase in phrases
    )


def contains_any(
    text: str,
    phrases: list[str],
) -> bool:
    """Check whether at least one required phrase exists in text."""

    normalized_text = text.lower()

    return any(
        phrase.lower() in normalized_text
        for phrase in phrases
    )


# ==================================================
# REFUND QUESTION DETECTION
# ==================================================

def is_refund_question(question: str) -> bool:
    """Identify questions about refunds or getting money back."""

    question_lower = question.lower()

    refund_keywords = [
        "refund",
        "refunds",
        "money back",
        "returned order",
        "return my order",
        "returning an order",
    ]

    return contains_any(
        question_lower,
        refund_keywords,
    )


# ==================================================
# IDENTIFY RELEVANT REFUND FACTS
# ==================================================

def select_relevant_refund_facts(
    question: str,
    supported_facts: dict[str, dict[str, str]],
) -> list[str]:
    """
    Identify which refund facts are relevant to the question.

    Specific payment-method questions select only that method.

    General refund questions select all supported refund facts.

    A returned-item processing question selects only the
    returned-item processing fact.
    """

    question_lower = question.lower()

    # --------------------------------------------------
    # 1. SPECIFIC PAYMENT METHOD QUESTIONS
    # --------------------------------------------------

    if contains_any(
        question_lower,
        [
            "gift card",
            "giftcard",
        ],
    ):
        selected = ["gift_card"]

        logger.info(
            "Refund question intent identified: Gift Card."
        )

        return [
            fact for fact in selected
            if fact in supported_facts
        ]

    if contains_any(
        question_lower,
        [
            "pay by bank",
            "bank refund",
            "bank payment",
        ],
    ):
        selected = ["pay_by_bank"]

        logger.info(
            "Refund question intent identified: Pay by Bank."
        )

        return [
            fact for fact in selected
            if fact in supported_facts
        ]

    if contains_any(
        question_lower,
        [
            "credit card",
            "debit card",
            "card refund",
            "card payment",
        ],
    ):
        selected = ["card_refund"]

        logger.info(
            "Refund question intent identified: Card refund."
        )

        return [
            fact for fact in selected
            if fact in supported_facts
        ]

    # --------------------------------------------------
    # 2. RETURN PROCESSING QUESTIONS
    # --------------------------------------------------

    return_processing_keywords = [
        "return processing",
        "process a returned item",
        "processing a returned item",
        "process my return",
        "processing my return",
        "how long does a return take",
        "how long to process a return",
        "receive and process a return",
    ]

    if contains_any(
        question_lower,
        return_processing_keywords,
    ):
        selected = ["return_processing"]

        logger.info(
            "Refund question intent identified: "
            "Returned-item processing."
        )

        return [
            fact for fact in selected
            if fact in supported_facts
        ]

    # --------------------------------------------------
    # 3. GENERAL REFUND QUESTIONS
    # --------------------------------------------------

    # A general question such as:
    # "How long does it take to receive a refund
    # after returning an order?"
    #
    # should include all supported relevant refund facts.

    logger.info(
        "Refund question intent identified: General refund timing."
    )

    return [
        fact_name
        for fact_name in REFUND_FACTS
        if fact_name in supported_facts
    ]


# ==================================================
# FIND SUPPORTED REFUND FACTS
# ==================================================

def extract_supported_refund_facts(
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """
    Find refund facts explicitly supported by retrieved chunks.

    A fact is included only when its required evidence
    is present in the retrieved document content.
    """

    logger.info(
        "Checking retrieved evidence for supported refund facts."
    )

    supported_facts = {}

    for fact_name, rules in REFUND_FACTS.items():

        for chunk in retrieved_chunks:

            content = chunk.get("content", "")

            if not isinstance(content, str) or not content.strip():
                continue

            # Check primary source conditions.
            if not contains_all(
                content,
                rules["source_conditions"],
            ):
                continue

            # Check payment method conditions when required.
            if "source_payment_conditions" in rules:

                if not contains_any(
                    content,
                    rules["source_payment_conditions"],
                ):
                    continue

            # Check payment timeline conditions when required.
            if "source_time_conditions" in rules:

                if not contains_any(
                    content,
                    rules["source_time_conditions"],
                ):
                    continue

            source_url = chunk.get("source_url", "")

            if not isinstance(source_url, str):
                source_url = ""

            document_name = chunk.get(
                "document_name",
                "Unknown document",
            )

            supported_facts[fact_name] = {
                "sentence": rules["sentence"],
                "source_url": source_url.strip(),
                "document_name": str(document_name),
            }

            # One valid source is enough for each fact.
            break

    logger.info(
        "Refund evidence extraction completed | Supported facts: %s",
        len(supported_facts),
    )

    logger.debug(
        "Supported refund fact names: %s",
        list(supported_facts.keys()),
    )

    return supported_facts


# ==================================================
# CHECK WHETHER ANSWER CONTAINS A REFUND FACT
# ==================================================

def answer_contains_refund_fact(
    answer: str,
    fact_name: str,
) -> bool:
    """Check whether an answer already contains a specific refund fact."""

    rules = REFUND_FACTS[fact_name]

    answer_lower = answer.lower()

    answer_has_fact = contains_all(
        answer_lower,
        rules["answer_conditions"],
    )

    if (
        answer_has_fact
        and "answer_payment_conditions" in rules
    ):
        answer_has_fact = contains_any(
            answer_lower,
            rules["answer_payment_conditions"],
        )

    if (
        answer_has_fact
        and "answer_time_conditions" in rules
    ):
        answer_has_fact = contains_any(
            answer_lower,
            rules["answer_time_conditions"],
        )

    return answer_has_fact


# ==================================================
# BUILD CORRECTED REFUND ANSWER
# ==================================================

def build_corrected_refund_answer(
    relevant_facts: dict[str, dict[str, str]],
) -> str:
    """
    Build a structured answer using only relevant supported facts.

    Source references are attached only for facts included
    in the corrected answer.
    """

    answer_parts = []

    if "return_processing" in relevant_facts:
        answer_parts.append(
            relevant_facts["return_processing"]["sentence"]
        )

    payment_fact_names = [
        "card_refund",
        "gift_card",
        "pay_by_bank",
    ]

    available_payment_facts = [
        relevant_facts[fact_name]["sentence"]
        for fact_name in payment_fact_names
        if fact_name in relevant_facts
    ]

    if available_payment_facts:

        if "return_processing" in relevant_facts:
            answer_parts.append(
                "After the refund is issued, the timeline "
                "depends on the payment method:"
            )
        elif len(available_payment_facts) > 1:
            answer_parts.append(
                "The refund timeframe depends on the payment method:"
            )

        answer_parts.extend(
            f"- {sentence}"
            for sentence in available_payment_facts
        )

    # --------------------------------------------------
    # SOURCE REFERENCES
    # --------------------------------------------------

    source_references = []
    seen_urls = set()

    for fact in relevant_facts.values():

        source_url = fact.get("source_url", "").strip()

        document_name = fact.get(
            "document_name",
            "Amazon UK Help",
        )

        if source_url and source_url not in seen_urls:

            seen_urls.add(source_url)

            source_references.append(
                f"- {document_name}: {source_url}"
            )

    if source_references:
        answer_parts.append(
            "Source references:\n"
            + "\n".join(source_references)
        )

    return "\n\n".join(answer_parts)


# ==================================================
# CHECK ANSWER COMPLETENESS
# ==================================================

def validate_answer_completeness(
    answer: str,
    supported_facts: dict[str, dict[str, str]],
    question: str | None = None,
) -> tuple[str, list[str]]:
    """
    Validate the generated answer against retrieved evidence.

    When question is provided, only relevant refund facts
    are checked.

    When question is omitted, all supported facts are checked
    for backwards compatibility with existing tests.
    """

    logger.info(
        "Starting refund answer completeness validation."
    )

    # --------------------------------------------------
    # SELECT RELEVANT FACTS
    # --------------------------------------------------

    if question is None:

        relevant_fact_names = list(
            supported_facts.keys()
        )

    else:

        relevant_fact_names = select_relevant_refund_facts(
            question=question,
            supported_facts=supported_facts,
        )

    relevant_facts = {
        fact_name: supported_facts[fact_name]
        for fact_name in relevant_fact_names
    }

    logger.info(
        "Refund facts selected for validation: %s",
        relevant_fact_names,
    )

    if not relevant_facts:

        logger.warning(
            "No relevant supported refund facts found."
        )

        return answer, []

    # --------------------------------------------------
    # FIND MISSING AND IRRELEVANT FACTS
    # --------------------------------------------------

    missing_facts = []

    for fact_name in relevant_facts:

        if not answer_contains_refund_fact(
            answer,
            fact_name,
        ):
            missing_facts.append(fact_name)

    irrelevant_facts = []

    for fact_name in supported_facts:

        if fact_name in relevant_facts:
            continue

        if answer_contains_refund_fact(
            answer,
            fact_name,
        ):
            irrelevant_facts.append(fact_name)

    logger.info(
        "Refund answer validation | Missing relevant facts: %s | "
        "Irrelevant facts detected: %s",
        missing_facts,
        irrelevant_facts,
    )

    # --------------------------------------------------
    # PRESERVE ANSWER WHEN IT IS CORRECT
    # --------------------------------------------------

    if not missing_facts and not irrelevant_facts:

        logger.info(
            "Refund answer completeness validation passed."
        )

        return answer, []

    # --------------------------------------------------
    # REBUILD ANSWER USING ONLY RELEVANT FACTS
    # --------------------------------------------------

    if missing_facts:

        logger.warning(
            "Refund answer is missing relevant facts: %s",
            missing_facts,
        )

    if irrelevant_facts:

        logger.warning(
            "Removing irrelevant refund facts from answer: %s",
            irrelevant_facts,
        )

    formatted_answer = build_corrected_refund_answer(
        relevant_facts=relevant_facts,
    )

    logger.info(
        "Refund answer correction completed | "
        "Missing facts added: %s | Irrelevant facts removed: %s | "
        "Final answer length: %s",
        len(missing_facts),
        len(irrelevant_facts),
        len(formatted_answer),
    )

    return formatted_answer, missing_facts


# ==================================================
# ANSWER VALIDATION LAYER
# ==================================================

def validate_and_complete_answer(
    question: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """
    Validate the generated answer against retrieved evidence.

    Supports question-aware deterministic completeness checks
    for refund timing questions.

    Other question categories are returned unchanged.
    """

    logger.info("Starting answer validation layer.")

    validation_report = {
        "is_refund_question": False,
        "supported_facts": [],
        "missing_facts_added": [],
        "validation_status": "not_applicable",
    }

    if not is_refund_question(question):

        logger.info(
            "Refund-specific validation not applicable to this question."
        )

        return answer, validation_report

    validation_report["is_refund_question"] = True

    logger.info(
        "Refund-related question detected. "
        "Running question-aware evidence checks."
    )

    # --------------------------------------------------
    # STEP 1: EXTRACT SUPPORTED FACTS
    # --------------------------------------------------

    supported_facts = extract_supported_refund_facts(
        retrieved_chunks
    )

    validation_report["supported_facts"] = list(
        supported_facts.keys()
    )

    # --------------------------------------------------
    # STEP 2: SELECT AND VALIDATE RELEVANT FACTS
    # --------------------------------------------------

    completed_answer, missing_facts = (
        validate_answer_completeness(
            answer=answer,
            supported_facts=supported_facts,
            question=question,
        )
    )

    validation_report["missing_facts_added"] = missing_facts

    if missing_facts:
        validation_report["validation_status"] = "completed"
    else:
        validation_report["validation_status"] = "passed"

    logger.info(
        "Answer validation completed | Status: %s | "
        "Evidence facts: %s | Missing relevant facts added: %s",
        validation_report["validation_status"],
        len(validation_report["supported_facts"]),
        len(validation_report["missing_facts_added"]),
    )

    return completed_answer, validation_report


# ==================================================
# MAIN RAG PIPELINE
# ==================================================

def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> dict[str, Any]:
    """
    Execute the complete RAG pipeline.

    Args:
        question: Customer question.
        top_k: Number of chunks to retrieve.
        rrf_k: Reciprocal Rank Fusion constant.

    Returns:
        Dictionary containing question, answer,
        retrieved chunks, source references and validation report.
    """

    if not isinstance(question, str) or not question.strip():

        logger.warning(
            "RAG request rejected: empty customer question."
        )

        raise ValueError("Customer question cannot be empty.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):

        logger.warning(
            "RAG request rejected: invalid top_k value."
        )

        raise ValueError("top_k must be at least 1.")

    if (
        isinstance(rrf_k, bool)
        or not isinstance(rrf_k, int)
        or rrf_k < 1
    ):

        logger.warning(
            "RAG request rejected: invalid rrf_k value."
        )

        raise ValueError("rrf_k must be at least 1.")

    question = question.strip()

    logger.info(
        "RAG pipeline started | Top K: %s | RRF K: %s | "
        "Question length: %s",
        top_k,
        rrf_k,
        len(question),
    )

    print("\n" + "=" * 70)
    print("AMAZON UK CUSTOMER SUPPORT RAG ASSISTANT")
    print("=" * 70)

    print("\nCUSTOMER QUESTION")
    print("-" * 70)
    print(question)

    try:

        # --------------------------------------------------
        # STEP 1: HYBRID RETRIEVAL
        # --------------------------------------------------

        logger.info(
            "RAG Step 1: Starting hybrid retrieval."
        )

        print("\nSTEP 1: RETRIEVING RELEVANT DOCUMENTS")
        print("-" * 70)

        retrieved_chunks = retrieve_relevant_chunks(
            question=question,
            top_k=top_k,
            rrf_k=rrf_k,
        )

        if not retrieved_chunks:

            logger.warning(
                "RAG pipeline stopped: no relevant chunks retrieved."
            )

            return {
                "question": question,
                "answer": (
                    "I couldn't find enough information in the "
                    "available Amazon UK help documents to answer "
                    "your question."
                ),
                "sources": [],
                "retrieved_chunks": [],
                "answer_validation": {
                    "validation_status": "no_retrieved_context",
                    "supported_facts": [],
                    "missing_facts_added": [],
                },
            }

        logger.info(
            "Hybrid retrieval completed | Retrieved chunks: %s",
            len(retrieved_chunks),
        )

        print(
            f"Successfully retrieved "
            f"{len(retrieved_chunks)} document chunks."
        )

        # --------------------------------------------------
        # STEP 2: BUILD CONTEXT
        # --------------------------------------------------

        logger.info(
            "RAG Step 2: Building retrieved context."
        )

        print("\nSTEP 2: BUILDING RETRIEVED CONTEXT")
        print("-" * 70)

        context = build_context(retrieved_chunks)

        print("Context built successfully.")
        print(f"Context characters: {len(context):,}")

        # --------------------------------------------------
        # STEP 3: EXTRACT SOURCES
        # --------------------------------------------------

        logger.info(
            "RAG Step 3: Extracting source references."
        )

        sources = extract_sources(retrieved_chunks)

        print(f"Unique source documents: {len(sources)}")

        # --------------------------------------------------
        # STEP 4: GENERATE ANSWER USING OLLAMA
        # --------------------------------------------------

        logger.info(
            "RAG Step 4: Generating answer with Ollama."
        )

        print("\nSTEP 3: GENERATING ANSWER WITH OLLAMA")
        print("-" * 70)

        answer = generate_answer(
            question=question,
            context=context,
        )

        logger.info(
            "LLM answer received | Answer length: %s",
            len(answer),
        )

        # --------------------------------------------------
        # STEP 5: VALIDATE ANSWER COMPLETENESS
        # --------------------------------------------------

        logger.info(
            "RAG Step 5: Validating answer completeness."
        )

        print("\nSTEP 4: VALIDATING ANSWER COMPLETENESS")
        print("-" * 70)

        answer, validation_report = validate_and_complete_answer(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
        )

        print(
            "Validation status:",
            validation_report["validation_status"],
        )

        print(
            "Supported facts:",
            len(validation_report["supported_facts"]),
        )

        print(
            "Missing facts added:",
            len(validation_report["missing_facts_added"]),
        )

        if validation_report["missing_facts_added"]:
            print(
                "Added facts:",
                ", ".join(
                    validation_report["missing_facts_added"]
                ),
            )

        # --------------------------------------------------
        # STEP 6: RETURN FINAL RESPONSE
        # --------------------------------------------------

        result = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "answer_validation": validation_report,
        }

        logger.info(
            "RAG pipeline completed successfully | "
            "Retrieved chunks: %s | Sources: %s | "
            "Validation status: %s",
            len(retrieved_chunks),
            len(sources),
            validation_report["validation_status"],
        )

        print("\nRAG PIPELINE COMPLETED SUCCESSFULLY.")

        return result

    except Exception:

        logger.exception(
            "RAG pipeline failed during question processing."
        )

        raise


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    logger.info(
        "Starting standalone RAG pipeline test."
    )

    test_question = (
        "How long does it take to receive a refund "
        "after returning an order?"
    )

    result = answer_question(
        question=test_question,
        top_k=5,
        rrf_k=60,
    )

    print("\n" + "=" * 70)
    print("FINAL CUSTOMER SUPPORT ANSWER")
    print("=" * 70)

    print(result["answer"])

    print("\nANSWER VALIDATION REPORT")
    print("-" * 70)

    for key, value in result["answer_validation"].items():
        print(f"{key}: {value}")

    print("\nSOURCE REFERENCES")
    print("-" * 70)

    for index, source in enumerate(
        result["sources"],
        start=1,
    ):
        print(f"\n{index}. {source['document_name']}")
        print(f"   URL: {source['source_url']}")

    logger.info(
        "Standalone RAG pipeline test completed successfully."
    )

    print("\nEND OF RAG PIPELINE TEST.")
