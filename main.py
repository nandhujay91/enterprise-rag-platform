
"""
Main application entry point.

Amazon UK Customer Support RAG Assistant
"""

from fastapi import FastAPI

from src.api.routes import router


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Amazon UK Customer Support RAG Assistant",
    description=(
        "An AI-powered customer support assistant "
        "using Retrieval-Augmented Generation (RAG)."
    ),
    version="1.0.0",
)


# ==================================================
# REGISTER API ROUTES
# ==================================================

app.include_router(router)


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Amazon UK Customer Support RAG Assistant API",
        "status": "running",
        "documentation": "/docs",
    }
