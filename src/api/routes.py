
"""
FastAPI routes for the Amazon UK Customer Support RAG Assistant.
"""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.rag_pipeline import answer_question
from src.utils.logger import get_logger


# ==================================================
# LOGGER AND ROUTER
# ==================================================

logger = get_logger(__name__)

router = APIRouter()

logger.info("Customer support API routes initialized.")


# ==================================================
# REQUEST MODEL
# ==================================================

class ChatRequest(BaseModel):
    """Validate incoming customer questions."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Customer question about Amazon UK support.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve.",
    )

    rrf_k: int = Field(
        default=60,
        ge=1,
        description="Reciprocal Rank Fusion constant.",
    )


# ==================================================
# RESPONSE MODELS
# ==================================================

class SourceReference(BaseModel):
    """Represent a source document returned by the RAG pipeline."""

    document_name: str
    source_url: str


class ChatResponse(BaseModel):
    """Define the customer support API response."""

    question: str
    answer: str
    sources: list[SourceReference]
    answer_validation: dict[str, Any]
    retrieved_chunk_count: int


class HealthResponse(BaseModel):
    """Define the API health response."""

    status: str
    service: str


# ==================================================
# HEALTH ENDPOINT
# ==================================================

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check():
    """Check whether the API is responding."""

    logger.debug("Health check request received.")

    try:
        response = HealthResponse(
            status="healthy",
            service="Amazon UK Customer Support RAG Assistant",
        )

        logger.debug("Health check completed successfully.")

        return response

    except Exception:
        logger.exception("Health check failed.")
        raise


# ==================================================
# CHAT ENDPOINT
# ==================================================

@router.post(
    "/api/v1/chat",
    response_model=ChatResponse,
    tags=["Customer Support"],
)
def chat(request: ChatRequest):
    """
    Receive a customer question and return a RAG-generated answer.
    """

    logger.info(
        "Chat request received | Question length: %s | "
        "Top K: %s | RRF K: %s",
        len(request.question),
        request.top_k,
        request.rrf_k,
    )

    try:
        # --------------------------------------------------
        # STEP 1: EXECUTE RAG PIPELINE
        # --------------------------------------------------

        logger.info("Starting RAG pipeline from API endpoint.")

        result = answer_question(
            question=request.question,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
        )

        # --------------------------------------------------
        # STEP 2: BUILD API RESPONSE
        # --------------------------------------------------

        retrieved_chunk_count = len(
            result["retrieved_chunks"]
        )

        response = ChatResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            answer_validation=result["answer_validation"],
            retrieved_chunk_count=retrieved_chunk_count,
        )

        # --------------------------------------------------
        # STEP 3: LOG SUCCESS
        # --------------------------------------------------

        logger.info(
            "Chat request completed successfully | "
            "Retrieved chunks: %s | Sources: %s | "
            "Validation status: %s",
            retrieved_chunk_count,
            len(result["sources"]),
            result["answer_validation"].get(
                "validation_status",
                "unknown",
            ),
        )

        return response

    # --------------------------------------------------
    # VALUE ERRORS
    # --------------------------------------------------

    except ValueError as exc:

        logger.warning(
            "Chat request rejected due to invalid input or processing value: %s",
            exc,
        )

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    # --------------------------------------------------
    # HTTP ERRORS
    # --------------------------------------------------

    except HTTPException:

        logger.warning(
            "Chat request stopped due to an HTTP exception."
        )

        raise

    # --------------------------------------------------
    # UNEXPECTED ERRORS
    # --------------------------------------------------

    except Exception:

        logger.exception(
            "Unexpected error while processing customer support request."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "The customer support service could not "
                "process your request."
            ),
        ) from None
