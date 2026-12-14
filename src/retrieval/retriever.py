
from typing import Any

from src.embeddings.embedder import load_embedding_model
from src.vectordb.vector_store import search_hybrid_chunks
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


# ==================================================
# CONFIGURATION
# ==================================================

RETRIEVAL_CONFIG = load_config().get("retrieval", {})

if not isinstance(RETRIEVAL_CONFIG, dict):
    raise ValueError(
        "Retrieval configuration must be a YAML mapping."
    )


def get_positive_integer_config(
    key: str,
    default: int,
) -> int:
    """
    Read and validate a positive integer retrieval setting.
    """

    value = RETRIEVAL_CONFIG.get(key, default)

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"Retrieval configuration '{key}' "
            "must be a positive integer."
        )

    return value


DEFAULT_TOP_K = get_positive_integer_config(
    "default_top_k", 5
)

DEFAULT_RRF_K = get_positive_integer_config(
    "default_rrf_k", 60
)

RETRIEVAL_MULTIPLIER = get_positive_integer_config(
    "retrieval_multiplier", 3
)

MIN_CANDIDATES = get_positive_integer_config(
    "min_candidates", 10
)

MIN_RELEVANCE_SCORE = get_positive_integer_config(
    "min_relevance_score", 2
)


logger.info(
    "Retrieval configuration loaded | "
    "Top K: %s | RRF K: %s | Multiplier: %s | "
    "Minimum candidates: %s | Minimum relevance score: %s",
    DEFAULT_TOP_K,
    DEFAULT_RRF_K,
    RETRIEVAL_MULTIPLIER,
    MIN_CANDIDATES,
    MIN_RELEVANCE_SCORE,
)


# ==================================================

# ==================================================
# DOCUMENT RELEVANCE CONFIGURATION
# ==================================================

DOCUMENT_INTENTS = {
    "refund": [
        "refunds",
        "returns policy",
    ],
    "tracking": [
        "tracking your package",
    ],
    "late_delivery": [
        "late deliveries",
    ],
    "cancellation": [
        "cancel orders",
    ],
    "return": [
        "returns policy",
    ],
    "payment": [
        "manage payment methods",
    ],
}


# ==================================================
# CHUNK RELEVANCE CONFIGURATION
# ==================================================

# Each nested list represents one relevance group.
# One point is awarded when any keyword in that
# group appears in the chunk.

CHUNK_RELEVANCE_KEYWORDS = {

    "refund": [
        [
            "refund",
            "refunded",
            "refunds",
        ],
        [
            "credit card",
            "debit card",
            "gift card",
            "pay by bank",
            "payment method",
            "bank account",
        ],
        [
            "processing time",
            "business days",
            "two to four hours",
            "minutes after",
            "refund timeframe",
            "refund time",
            "maximum of 14 days",
            "within a maximum of 14 days",
        ],
        [
            "refund confirmation",
            "issue the refund",
            "issued the refund",
            "receive your refund",
            "refund status",
        ],
    ],

    "tracking": [
        [
            "track your package",
            "track my package",
            "tracking your package",
            "track your order",
        ],
        [
            "tracking number",
            "tracking information",
            "shipment status",
            "delivery status",
        ],
        [
            "carrier",
            "delivery progress",
            "package location",
            "estimated delivery",
        ],
    ],

    "late_delivery": [
        [
            "late delivery",
            "delayed delivery",
            "delivery is late",
            "delivered late",
            "delivery delay",
        ],
        [
            "estimated delivery date",
            "guaranteed delivery date",
            "delivery date",
            "delivery window",
        ],
        [
            "package hasn't arrived",
            "package has not arrived",
            "not received",
            "missing package",
            "undelivered",
        ],
        [
            "contact customer service",
            "contact us",
            "carrier",
            "tracking information",
        ],
    ],

    "cancellation": [
        [
            "cancel order",
            "cancel your order",
            "cancellation",
            "cancelled order",
        ],
        [
            "your orders",
            "order details",
            "order status",
        ],
        [
            "cancel items",
            "request cancellation",
            "cancellation request",
        ],
    ],

    "return": [
        [
            "return policy",
            "return an item",
            "return your item",
            "return window",
            "returns policy",
        ],
        [
            "30 days",
            "14 days",
            "return period",
            "within the return",
        ],
        [
            "return label",
            "return shipping",
            "return postage",
            "returns centre",
            "returns support centre",
        ],
        [
            "eligible for return",
            "return eligibility",
            "unused and undamaged",
        ],
    ],

    "payment": [
        [
            "payment method",
            "payment methods",
            "manage payment",
        ],
        [
            "credit card",
            "debit card",
            "bank account",
            "gift card",
        ],
        [
            "add a payment",
            "remove a payment",
            "edit payment",
            "update payment",
        ],
    ],
}


# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

_model = None


def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    global _model

    if _model is None:
        logger.info(
            "Loading embedding model for retrieval."
        )

        try:
            _model = load_embedding_model()

            logger.info(
                "Retrieval embedding model loaded successfully."
            )

        except Exception:
            logger.exception(
                "Failed to load retrieval embedding model."
            )
            raise

    return _model

def get_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    global _model

    if _model is None:
        logger.info(
            "Loading embedding model for retrieval."
        )

        try:
            _model = load_embedding_model()

            logger.info(
                "Retrieval embedding model loaded successfully."
            )

        except Exception:
            logger.exception(
                "Failed to load retrieval embedding model."
            )
            raise

    return _model


# ==================================================
# GENERATE QUERY EMBEDDING
# ==================================================

def generate_query_embedding(question: str):
    """
    Convert the customer question into an embedding.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    model = get_embedding_model()

    try:
        query_embedding = model.encode(
            question.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        logger.debug(
            "Query embedding generated successfully."
        )

        return query_embedding

    except Exception:
        logger.exception(
            "Failed to generate query embedding."
        )
        raise


# ==================================================
# IDENTIFY CUSTOMER QUESTION INTENT
# ==================================================

def identify_question_intent(question: str) -> str | None:
    """
    Identify the main customer-support topic.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    normalized_question = question.lower()

    refund_keywords = [
        "refund",
        "money back",
        "get my money back",
        "receive my money",
        "refund payment",
    ]

    if any(
        keyword in normalized_question
        for keyword in refund_keywords
    ):
        return "refund"

    late_delivery_keywords = [
        "late delivery",
        "delivery late",
        "delivery is late",
        "amazon delivery is late",
        "delayed delivery",
        "package delayed",
        "parcel delayed",
        "order delayed",
        "where is my order",
        "not delivered",
        "delivery delay",
        "delivery hasn't arrived",
        "delivery has not arrived",
        "arriving late",
        "package is late",
        "parcel is late",
    ]

    if any(
        keyword in normalized_question
        for keyword in late_delivery_keywords
    ):
        return "late_delivery"

    cancellation_keywords = [
        "cancel",
        "cancellation",
        "stop my order",
    ]

    if any(
        keyword in normalized_question
        for keyword in cancellation_keywords
    ):
        return "cancellation"

    tracking_keywords = [
        "track",
        "tracking",
        "tracking number",
        "track my package",
        "track my parcel",
        "track my order",
        "shipment status",
        "delivery status",
    ]

    if any(
        keyword in normalized_question
        for keyword in tracking_keywords
    ):
        return "tracking"

    return_keywords = [
        "return an item",
        "return my item",
        "return a product",
        "return policy",
        "return window",
        "send back",
        "returning an item",
    ]

    if any(
        keyword in normalized_question
        for keyword in return_keywords
    ):
        return "return"

    payment_keywords = [
        "payment method",
        "payment methods",
        "change payment",
        "update payment",
        "manage payment",
        "credit card",
        "debit card",
    ]

    if any(
        keyword in normalized_question
        for keyword in payment_keywords
    ):
        return "payment"

    return None


# ==================================================
# SCORE INDIVIDUAL CHUNKS
# ==================================================

def calculate_chunk_relevance_score(
    intent: str,
    chunk_content: str,
) -> int:
    """
    Calculate relevance using distinct keyword groups.

    One point is awarded for each matching group.
    Multiple keywords from the same group do not
    increase the score more than once.
    """

    if intent not in CHUNK_RELEVANCE_KEYWORDS:
        return 0

    if not isinstance(chunk_content, str):
        return 0

    content = chunk_content.lower()

    score = 0

    for keyword_group in CHUNK_RELEVANCE_KEYWORDS[intent]:

        group_matches = any(
            keyword in content
            for keyword in keyword_group
        )

        if group_matches:
            score += 1

    return score


# ==================================================
# DOCUMENT-LEVEL FILTERING
# ==================================================

def filter_documents_by_intent(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Retain chunks originating from documents
    allowed for the identified question intent.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if not retrieved_chunks:
        logger.warning(
            "Document filtering skipped: no retrieved chunks."
        )
        return []

    intent = identify_question_intent(question)

    print("\nDOCUMENT-LEVEL FILTER")
    print("-" * 60)

    if intent is None:
        logger.info(
            "Question intent not identified. "
            "Document filtering skipped."
        )

        print("Question intent: Not identified")
        print("No document filtering applied.")

        return retrieved_chunks

    allowed_documents = DOCUMENT_INTENTS[intent]

    filtered_chunks = [
        chunk
        for chunk in retrieved_chunks
        if str(chunk.get("document_name", "")).strip().lower()
        in allowed_documents
    ]

    excluded_count = (
        len(retrieved_chunks) - len(filtered_chunks)
    )

    logger.info(
        "Document filtering completed | Intent: %s | "
        "Candidates: %s | Matched: %s | Excluded: %s",
        intent,
        len(retrieved_chunks),
        len(filtered_chunks),
        excluded_count,
    )

    print(f"Question intent: {intent}")
    print(f"Candidate chunks: {len(retrieved_chunks)}")
    print(f"Matching document chunks: {len(filtered_chunks)}")
    print(f"Excluded chunks: {excluded_count}")

    if not filtered_chunks:
        logger.warning(
            "No matching documents found for intent '%s'. "
            "Keeping original retrieval results.",
            intent,
        )

        print(
            "WARNING: No matching documents. "
            "Keeping original results."
        )

        return retrieved_chunks

    return filtered_chunks


# ==================================================
# CHUNK-LEVEL RELEVANCE FILTERING
# ==================================================

def filter_chunks_by_relevance(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    min_score: int = MIN_RELEVANCE_SCORE,
) -> list[dict[str, Any]]:
    """
    Filter chunks using intent-specific keyword groups.

    Important:
    - Use relevance scores to decide which chunks to retain.
    - Preserve the original RRF ranking.
    - Do not reorder chunks using keyword scores.
    - Fall back to original chunks if no chunks qualify.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if (
        not isinstance(min_score, int)
        or isinstance(min_score, bool)
        or min_score < 1
    ):
        raise ValueError("min_score must be a positive integer.")

    if not retrieved_chunks:
        logger.warning(
            "Chunk relevance filtering skipped: no retrieved chunks."
        )
        return []

    intent = identify_question_intent(question)

    print("\nCHUNK-LEVEL RELEVANCE FILTER")
    print("-" * 60)

    if intent is None:
        logger.info(
            "Chunk relevance filtering skipped: "
            "question intent not identified."
        )

        print("Question intent not identified.")
        print("Chunk-level filtering skipped.")

        return retrieved_chunks

    filtered_chunks = []

    logger.info(
        "Starting chunk relevance filtering | "
        "Intent: %s | Chunks: %s | Minimum score: %s",
        intent,
        len(retrieved_chunks),
        min_score,
    )

    print(f"Question intent: {intent}")
    print(f"Chunks evaluated: {len(retrieved_chunks)}")
    print(f"Minimum relevance score: {min_score}")

    # Iterate in original hybrid retrieval order.
    # This preserves the RRF ranking.
    for chunk in retrieved_chunks:

        score = calculate_chunk_relevance_score(
            intent=intent,
            chunk_content=chunk.get("content", ""),
        )

        chunk_id = chunk.get("chunk_id", "unknown")

        print(
            f"Score: {score} | "
            f"Chunk: {chunk_id}"
        )

        logger.debug(
            "Chunk relevance score | Chunk: %s | Score: %s",
            chunk_id,
            score,
        )

        if score >= min_score:
            filtered_chunks.append(chunk)

    logger.info(
        "Chunk relevance filtering completed | "
        "Intent: %s | Qualified: %s | Evaluated: %s",
        intent,
        len(filtered_chunks),
        len(retrieved_chunks),
    )

    print(f"Chunks meeting threshold: {len(filtered_chunks)}")

    if not filtered_chunks:
        logger.warning(
            "No chunks met relevance threshold %s. "
            "Keeping original document-filtered results.",
            min_score,
        )

        print(
            "WARNING: No chunks met the relevance threshold. "
            "Keeping original document-filtered results."
        )

        return retrieved_chunks

    return filtered_chunks


# ==================================================
# COMPLETE RELEVANCE FILTERING
# ==================================================

def filter_relevant_chunks(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Apply document-level filtering followed by
    chunk-level relevance filtering.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if not retrieved_chunks:
        logger.warning(
            "Complete relevance filtering skipped: no candidates."
        )
        return []

    logger.info(
        "Starting complete relevance filtering | "
        "Candidates: %s",
        len(retrieved_chunks),
    )

    # Stage 1: Document-level filtering.
    document_filtered_chunks = filter_documents_by_intent(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    # Stage 2: Chunk-level relevance filtering.
    relevant_chunks = filter_chunks_by_relevance(
        question=question,
        retrieved_chunks=document_filtered_chunks,
    )

    print("\nCOMPLETE RELEVANCE FILTER SUMMARY")
    print("-" * 60)
    print(f"Original candidates: {len(retrieved_chunks)}")
    print(f"After filtering: {len(relevant_chunks)}")

    logger.info(
        "Complete relevance filtering finished | "
        "Original: %s | After document filter: %s | Final: %s",
        len(retrieved_chunks),
        len(document_filtered_chunks),
        len(relevant_chunks),
    )

    return relevant_chunks


# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def retrieve_relevant_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """
    Retrieve relevant Amazon UK support information.

    Steps:
        1. Generate query embedding.
        2. Perform vector search.
        3. Perform keyword search.
        4. Combine using Reciprocal Rank Fusion.
        5. Apply document-level filtering.
        6. Apply chunk-level relevance filtering.
        7. Return top-K chunks.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(rrf_k, int)
        or isinstance(rrf_k, bool)
        or rrf_k < 1
    ):
        raise ValueError("rrf_k must be a positive integer.")

    intent = identify_question_intent(question)

    logger.info(
        "Starting hybrid retrieval | Intent: %s | "
        "Top K: %s | RRF K: %s",
        intent or "unknown",
        top_k,
        rrf_k,
    )

    print("\nCUSTOMER QUESTION")
    print("-" * 60)
    print(question)

    try:
        # STEP 1: Generate query embedding.
        query_embedding = generate_query_embedding(question)

        logger.info(
            "Query embedding generated successfully."
        )

        # STEP 2: Retrieve additional candidates.
        candidate_k = max(
            top_k * RETRIEVAL_MULTIPLIER,
            MIN_CANDIDATES,
        )

        logger.info(
            "Hybrid retrieval candidate configuration | "
            "Candidate K: %s",
            candidate_k,
        )

        # STEP 3: Hybrid retrieval.
        retrieved_candidates = search_hybrid_chunks(
            query_embedding=query_embedding,
            question=question,
            top_k=candidate_k,
            rrf_k=rrf_k,
        )

        logger.info(
            "Hybrid search completed | Candidates retrieved: %s",
            len(retrieved_candidates),
        )

        print("\nHYBRID RETRIEVAL SUMMARY")
        print("-" * 60)
        print(f"Requested final results: {top_k}")
        print(f"Retrieved candidates: {len(retrieved_candidates)}")
        print(f"RRF constant: {rrf_k}")

        # STEP 4: Document and chunk filtering.
        relevant_chunks = filter_relevant_chunks(
            question=question,
            retrieved_chunks=retrieved_candidates,
        )

        # STEP 5: Return top-K results.
        final_chunks = relevant_chunks[:top_k]

        print("\nFINAL RETRIEVAL SUMMARY")
        print("-" * 60)
        print(f"Final relevant chunks: {len(final_chunks)}")

        logger.info(
            "Hybrid retrieval completed successfully | "
            "Candidates: %s | Relevant: %s | Returned: %s",
            len(retrieved_candidates),
            len(relevant_chunks),
            len(final_chunks),
        )

        return final_chunks

    except Exception:
        logger.exception(
            "Hybrid retrieval failed | Intent: %s",
            intent or "unknown",
        )
        raise



from typing import Any

from src.embeddings.embedder import load_embedding_model
from src.vectordb.vector_store import search_hybrid_chunks
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


logger = get_logger(__name__)


# ==================================================
# CONFIGURATION
# ==================================================

RETRIEVAL_CONFIG = load_config().get("retrieval", {})

if not isinstance(RETRIEVAL_CONFIG, dict):
    raise ValueError("Retrieval configuration must be a YAML mapping.")


def get_positive_integer_config(key: str, default: int) -> int:
    """Read and validate a positive integer retrieval setting."""

    value = RETRIEVAL_CONFIG.get(key, default)

    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise ValueError(
            f"Retrieval configuration '{key}' "
            "must be a positive integer."
        )

    return value


DEFAULT_TOP_K = get_positive_integer_config("default_top_k", 5)
DEFAULT_RRF_K = get_positive_integer_config("default_rrf_k", 60)
RETRIEVAL_MULTIPLIER = get_positive_integer_config(
    "retrieval_multiplier", 3
)
MIN_CANDIDATES = get_positive_integer_config("min_candidates", 10)
MIN_RELEVANCE_SCORE = get_positive_integer_config(
    "min_relevance_score", 2
)


logger.info(
    "Retrieval configuration loaded | "
    "Top K: %s | RRF K: %s | Multiplier: %s | "
    "Minimum candidates: %s | Minimum relevance score: %s",
    DEFAULT_TOP_K,
    DEFAULT_RRF_K,
    RETRIEVAL_MULTIPLIER,
    MIN_CANDIDATES,
    MIN_RELEVANCE_SCORE,
)


# ==================================================
# DOCUMENT RELEVANCE CONFIGURATION
# ==================================================

DOCUMENT_INTENTS = {
    "refund": [
        "refunds",
        "returns policy",
    ],
    "tracking": [
        "tracking your package",
    ],
    "late_delivery": [
        "late deliveries",
    ],
    "cancellation": [
        "cancel orders",
    ],
    "return": [
        "returns policy",
    ],
    "payment": [
        "manage payment methods",
    ],
}


# ==================================================
# CHUNK RELEVANCE CONFIGURATION
# ==================================================

# Each nested list represents one relevance group.
# One point is awarded for each matching group.

CHUNK_RELEVANCE_KEYWORDS = {

    "refund": [
        [
            "refund",
            "refunded",
            "refunds",
        ],
        [
            "credit card",
            "debit card",
            "gift card",
            "pay by bank",
            "payment method",
            "bank account",
        ],
        [
            "processing time",
            "business days",
            "two to four hours",
            "minutes after",
            "refund timeframe",
            "refund time",
            "maximum of 14 days",
            "within a maximum of 14 days",
        ],
        [
            "refund confirmation",
            "issue the refund",
            "issued the refund",
            "receive your refund",
            "refund status",
        ],
    ],

    "tracking": [
        [
            "track your package",
            "track my package",
            "tracking your package",
            "track your order",
        ],
        [
            "tracking number",
            "tracking information",
            "shipment status",
            "delivery status",
        ],
        [
            "carrier",
            "delivery progress",
            "package location",
            "estimated delivery",
        ],
    ],

    "late_delivery": [
        [
            "late delivery",
            "delayed delivery",
            "delivery is late",
            "delivered late",
            "delivery delay",
        ],
        [
            "estimated delivery date",
            "guaranteed delivery date",
            "delivery date",
            "delivery window",
        ],
        [
            "package hasn't arrived",
            "package has not arrived",
            "not received",
            "missing package",
            "undelivered",
        ],
        [
            "contact customer service",
            "contact us",
            "carrier",
            "tracking information",
        ],
    ],

    "cancellation": [
        [
            "cancel order",
            "cancel your order",
            "cancellation",
            "cancelled order",
        ],
        [
            "your orders",
            "order details",
            "order status",
        ],
        [
            "cancel items",
            "request cancellation",
            "cancellation request",
        ],
    ],

    "return": [
        [
            "return policy",
            "return an item",
            "return your item",
            "return window",
            "returns policy",
            "return most products",
        ],
        [
            "30 days",
            "14 days",
            "return period",
            "within the return",
            "within 30 days",
            "within 14 days",
        ],
        [
            "return label",
            "return shipping",
            "return postage",
            "returns centre",
            "returns support centre",
        ],
        [
            "eligible for return",
            "return eligibility",
            "unused and undamaged",
            "same condition",
            "diminished value",
            "not as described",
            "not fit for purpose",
            "satisfactory quality",
            "defective items",
            "damaged items",
        ],
    ],

    "payment": [
        [
            "payment method",
            "payment methods",
            "manage payment",
        ],
        [
            "credit card",
            "debit card",
            "bank account",
            "gift card",
        ],
        [
            "add a payment",
            "remove a payment",
            "edit payment",
            "update payment",
        ],
    ],
}


# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it."""

    global _model

    if _model is None:
        logger.info("Loading embedding model for retrieval.")

        try:
            _model = load_embedding_model()

            logger.info(
                "Retrieval embedding model loaded successfully."
            )

        except Exception:
            logger.exception(
                "Failed to load retrieval embedding model."
            )
            raise

    return _model


# ==================================================
# GENERATE QUERY EMBEDDING
# ==================================================

def generate_query_embedding(question: str):
    """Convert the customer question into an embedding."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    model = get_embedding_model()

    try:
        query_embedding = model.encode(
            question.strip(),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        logger.debug("Query embedding generated successfully.")

        return query_embedding

    except Exception:
        logger.exception("Failed to generate query embedding.")
        raise


# ==================================================
# IDENTIFY CUSTOMER QUESTION INTENT
# ==================================================

def identify_question_intent(question: str) -> str | None:
    """Identify the main customer-support topic."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    normalized_question = question.lower()

    refund_keywords = [
        "refund",
        "money back",
        "get my money back",
        "receive my money",
        "refund payment",
    ]

    if any(keyword in normalized_question for keyword in refund_keywords):
        return "refund"

    late_delivery_keywords = [
        "late delivery",
        "delivery late",
        "delivery is late",
        "amazon delivery is late",
        "delayed delivery",
        "package delayed",
        "parcel delayed",
        "order delayed",
        "where is my order",
        "not delivered",
        "delivery delay",
        "delivery hasn't arrived",
        "delivery has not arrived",
        "arriving late",
        "package is late",
        "parcel is late",
    ]

    if any(
        keyword in normalized_question
        for keyword in late_delivery_keywords
    ):
        return "late_delivery"

    cancellation_keywords = [
        "cancel",
        "cancellation",
        "stop my order",
    ]

    if any(
        keyword in normalized_question
        for keyword in cancellation_keywords
    ):
        return "cancellation"

    tracking_keywords = [
        "track",
        "tracking",
        "tracking number",
        "track my package",
        "track my parcel",
        "track my order",
        "shipment status",
        "delivery status",
    ]

    if any(
        keyword in normalized_question
        for keyword in tracking_keywords
    ):
        return "tracking"

    return_keywords = [
        "return an item",
        "return my item",
        "return a product",
        "return policy",
        "return window",
        "send back",
        "returning an item",
    ]

    if any(
        keyword in normalized_question
        for keyword in return_keywords
    ):
        return "return"

    payment_keywords = [
        "payment method",
        "payment methods",
        "change payment",
        "update payment",
        "manage payment",
        "credit card",
        "debit card",
    ]

    if any(
        keyword in normalized_question
        for keyword in payment_keywords
    ):
        return "payment"

    return None


# ==================================================
# SCORE INDIVIDUAL CHUNKS
# ==================================================

def calculate_chunk_relevance_score(
    intent: str,
    chunk_content: str,
) -> int:
    """
    Calculate relevance using distinct keyword groups.

    One point is awarded for each matching group.
    Multiple keywords from the same group do not
    increase the score more than once.
    """

    if intent not in CHUNK_RELEVANCE_KEYWORDS:
        return 0

    if not isinstance(chunk_content, str):
        return 0

    content = chunk_content.lower()

    score = 0

    for keyword_group in CHUNK_RELEVANCE_KEYWORDS[intent]:

        group_matches = any(
            keyword in content
            for keyword in keyword_group
        )

        if group_matches:
            score += 1

    return score


# ==================================================
# DOCUMENT-LEVEL FILTERING
# ==================================================

def filter_documents_by_intent(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Retain chunks from documents allowed for the question intent."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if not retrieved_chunks:
        logger.warning(
            "Document filtering skipped: no retrieved chunks."
        )
        return []

    intent = identify_question_intent(question)

    print("\nDOCUMENT-LEVEL FILTER")
    print("-" * 60)

    if intent is None:
        logger.info(
            "Question intent not identified. "
            "Document filtering skipped."
        )

        print("Question intent: Not identified")
        print("No document filtering applied.")

        return retrieved_chunks

    allowed_documents = DOCUMENT_INTENTS[intent]

    filtered_chunks = [
        chunk
        for chunk in retrieved_chunks
        if str(chunk.get("document_name", "")).strip().lower()
        in allowed_documents
    ]

    excluded_count = len(retrieved_chunks) - len(filtered_chunks)

    logger.info(
        "Document filtering completed | Intent: %s | "
        "Candidates: %s | Matched: %s | Excluded: %s",
        intent,
        len(retrieved_chunks),
        len(filtered_chunks),
        excluded_count,
    )

    print(f"Question intent: {intent}")
    print(f"Candidate chunks: {len(retrieved_chunks)}")
    print(f"Matching document chunks: {len(filtered_chunks)}")
    print(f"Excluded chunks: {excluded_count}")

    if not filtered_chunks:
        logger.warning(
            "No matching documents found for intent '%s'. "
            "Keeping original retrieval results.",
            intent,
        )

        print(
            "WARNING: No matching documents. "
            "Keeping original results."
        )

        return retrieved_chunks

    return filtered_chunks


# ==================================================
# CHUNK-LEVEL RELEVANCE FILTERING AND RANKING
# ==================================================


def filter_chunks_by_relevance(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    min_score: int = MIN_RELEVANCE_SCORE,
) -> list[dict[str, Any]]:
    """
    Filter chunks using intent-specific keyword groups.

    Preserve the original hybrid RRF ranking.
    Relevance scores determine eligibility, not ranking.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if (
        not isinstance(min_score, int)
        or isinstance(min_score, bool)
        or min_score < 1
    ):
        raise ValueError("min_score must be a positive integer.")

    if not retrieved_chunks:
        logger.warning(
            "Chunk relevance filtering skipped: no retrieved chunks."
        )
        return []

    intent = identify_question_intent(question)

    print("\nCHUNK-LEVEL RELEVANCE FILTER")
    print("-" * 60)

    if intent is None:
        logger.info(
            "Question intent not identified. "
            "Chunk-level filtering skipped."
        )
        return retrieved_chunks

    filtered_chunks = []

    logger.info(
        "Starting chunk relevance filtering | "
        "Intent: %s | Chunks: %s | Minimum score: %s",
        intent,
        len(retrieved_chunks),
        min_score,
    )

    for chunk in retrieved_chunks:

        score = calculate_chunk_relevance_score(
            intent=intent,
            chunk_content=chunk.get("content", ""),
        )

        chunk_id = chunk.get("chunk_id", "unknown")

        print(
            f"Relevance score: {score} | Chunk: {chunk_id}"
        )

        if score >= min_score:
            filtered_chunks.append(chunk)

    if not filtered_chunks:
        logger.warning(
            "No chunks met relevance threshold %s. "
            "Keeping original candidates.",
            min_score,
        )
        return retrieved_chunks

    logger.info(
        "Chunk relevance filtering completed | "
        "Qualified: %s | Evaluated: %s",
        len(filtered_chunks),
        len(retrieved_chunks),
    )

    # Keep the original RRF ranking.
    return filtered_chunks

# ==================================================
# COMPLETE RELEVANCE FILTERING
# ==================================================

def filter_relevant_chunks(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply document filtering followed by relevance filtering."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if not retrieved_chunks:
        logger.warning(
            "Complete relevance filtering skipped: no candidates."
        )
        return []

    logger.info(
        "Starting complete relevance filtering | Candidates: %s",
        len(retrieved_chunks),
    )

    # Stage 1: Document-level filtering.
    document_filtered_chunks = filter_documents_by_intent(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    # Stage 2: Relevance filtering and ranking.
    relevant_chunks = filter_chunks_by_relevance(
        question=question,
        retrieved_chunks=document_filtered_chunks,
    )

    print("\nCOMPLETE RELEVANCE FILTER SUMMARY")
    print("-" * 60)
    print(f"Original candidates: {len(retrieved_chunks)}")
    print(f"After document filtering: {len(document_filtered_chunks)}")
    print(f"After relevance filtering: {len(relevant_chunks)}")

    logger.info(
        "Complete relevance filtering finished | "
        "Original: %s | After document filter: %s | Final: %s",
        len(retrieved_chunks),
        len(document_filtered_chunks),
        len(relevant_chunks),
    )

    return relevant_chunks


# ==================================================
# HYBRID RETRIEVAL
# ==================================================

def retrieve_relevant_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """
    Retrieve relevant Amazon UK support information.

    Steps:
        1. Generate query embedding.
        2. Perform vector and keyword search.
        3. Combine results using Reciprocal Rank Fusion.
        4. Apply document-level filtering.
        5. Apply chunk-level relevance filtering.
        6. Rank chunks by relevance and RRF.
        7. Return top-K chunks.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Customer question cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(rrf_k, int)
        or isinstance(rrf_k, bool)
        or rrf_k < 1
    ):
        raise ValueError("rrf_k must be a positive integer.")

    intent = identify_question_intent(question)

    logger.info(
        "Starting hybrid retrieval | Intent: %s | "
        "Top K: %s | RRF K: %s",
        intent or "unknown",
        top_k,
        rrf_k,
    )

    print("\nCUSTOMER QUESTION")
    print("-" * 60)
    print(question)

    try:

        # STEP 1: Generate query embedding.
        query_embedding = generate_query_embedding(question)

        logger.info("Query embedding generated successfully.")

        # STEP 2: Retrieve additional candidates.
        candidate_k = max(
            top_k * RETRIEVAL_MULTIPLIER,
            MIN_CANDIDATES,
        )

        logger.info(
            "Hybrid retrieval candidate configuration | "
            "Candidate K: %s",
            candidate_k,
        )

        # STEP 3: Hybrid retrieval.
        retrieved_candidates = search_hybrid_chunks(
            query_embedding=query_embedding,
            question=question,
            top_k=candidate_k,
            rrf_k=rrf_k,
        )

        logger.info(
            "Hybrid search completed | Candidates retrieved: %s",
            len(retrieved_candidates),
        )

        print("\nHYBRID RETRIEVAL SUMMARY")
        print("-" * 60)
        print(f"Requested final results: {top_k}")
        print(f"Retrieved candidates: {len(retrieved_candidates)}")
        print(f"RRF constant: {rrf_k}")

        # STEP 4: Document and chunk filtering.
        relevant_chunks = filter_relevant_chunks(
            question=question,
            retrieved_chunks=retrieved_candidates,
        )

        # STEP 5: Return top-K results.
        final_chunks = relevant_chunks[:top_k]

        print("\nFINAL RETRIEVAL SUMMARY")
        print("-" * 60)
        print(f"Final relevant chunks: {len(final_chunks)}")

        logger.info(
            "Hybrid retrieval completed successfully | "
            "Candidates: %s | Relevant: %s | Returned: %s",
            len(retrieved_candidates),
            len(relevant_chunks),
            len(final_chunks),
        )

        return final_chunks

    except Exception:
        logger.exception(
            "Hybrid retrieval failed | Intent: %s",
            intent or "unknown",
        )
        raise


# ==================================================
# DISPLAY SEARCH RESULTS
# ==================================================

def display_retrieved_chunks(
    retrieved_chunks: list[dict[str, Any]],
) -> None:
    """Display retrieved chunks and source references."""

    print("\nHYBRID SEARCH RESULTS")
    print("=" * 60)

    if not retrieved_chunks:
        print("No relevant documents found.")

        logger.warning(
            "No retrieved chunks available to display."
        )

        return

    for rank, chunk in enumerate(retrieved_chunks, start=1):

        print(f"\nResult {rank}")
        print("-" * 60)

        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Document: {chunk['document_name']}")
        print(f"Category: {chunk['category']}")

        print(f"Vector rank: {chunk.get('vector_rank')}")
        print(f"Keyword rank: {chunk.get('keyword_rank')}")

        similarity = chunk.get("similarity_score")

        if similarity is not None:
            print(f"Vector similarity: {similarity:.4f}")
        else:
            print("Vector similarity: Not available")

        keyword_score = chunk.get("keyword_rank_score")

        if keyword_score is not None:
            print(f"Keyword score: {keyword_score:.4f}")
        else:
            print("Keyword score: Not available")

        print(f"RRF score: {chunk.get('rrf_score', 0.0):.6f}")

        relevance_score = calculate_chunk_relevance_score(
            identify_question_intent_for_display(chunk),
            chunk.get("content", ""),
        ) if False else None

        print("\nContent:")
        print(chunk["content"])

        print("\nSource URL:")
        print(chunk["source_url"])

    logger.info(
        "Displayed retrieved chunks | Count: %s",
        len(retrieved_chunks),
    )


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    question = "How do I get my money back after returning an order?"

    logger.info("Starting standalone retriever execution.")

    results = retrieve_relevant_chunks(
        question=question,
    )

    display_retrieved_chunks(results)

    logger.info(
        "Standalone retriever execution completed | Results: %s",
        len(results),
    )
