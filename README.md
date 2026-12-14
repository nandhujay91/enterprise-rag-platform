# Enterprise RAG Platform

**An end-to-end Retrieval-Augmented Generation (RAG) application built with Python, FastAPI, PostgreSQL, pgvector and LLMs.**

This project demonstrates how to build an AI-powered knowledge assistant that retrieves relevant information from business documents and generates answers based on the retrieved content.

The first use case is an **Amazon UK Customer Support Assistant**, designed to answer questions about refunds, returns, order tracking, delivery issues and payment methods.

The platform is designed with a reusable architecture that can be extended to other business domains and document collections.

## Business Problem

Customer support information is often spread across multiple documents and help pages. Finding the right information manually takes time and can lead to inconsistent answers.

This project addresses that problem by combining document search and Large Language Models (LLMs) to provide relevant, context-based answers.

## Key Features

- **Document Ingestion:** Collects and extracts text from customer support documents.
- **Text Chunking:** Splits documents into smaller, searchable sections while preserving metadata.
- **Embedding Generation:** Converts text into numerical vectors using Sentence Transformers.
- **Vector Database:** Stores document embeddings in PostgreSQL with pgvector.
- **Hybrid Search:** Combines semantic vector search and PostgreSQL keyword search.
- **Reciprocal Rank Fusion:** Combines search results using RRF.
- **Relevance Filtering:** Filters retrieved chunks based on question intent and content relevance.
- **LLM Integration:** Uses a local Qwen2.5:3b model through Ollama to generate answers.
- **Answer Validation:** Applies checks to improve answer relevance and factual consistency.
- **Retrieval Evaluation:** Measures retrieval performance using Precision@K and Recall@K.
- **REST API:** Exposes the application through FastAPI endpoints.
- **Automated Testing:** Includes tests for ingestion, chunking, retrieval, evaluation and API functionality.

## System Architecture

```text
          Amazon UK Help Documents
                    |
                    v
             Document Ingestion
                    |
                    v
             Text Extraction
                    |
                    v
              Text Chunking
                    |
                    v
           Metadata Preservation
                    |
                    v
           Embedding Generation
                    |
                    v
          PostgreSQL + pgvector
                    |
                    |
User Question ------+
       |
       v
  FastAPI Endpoint
       |
       v
  Hybrid Retrieval
  /             \
Vector Search  Keyword Search
  \             /
       |
       v
 Reciprocal Rank Fusion
       |
       v
 Relevance Filtering
       |
       v
 Context Construction
       |
       v
 LLM Answer Generation
       |
       v
 Answer Validation
       |
       v
  Final API Response
```

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| API Development | FastAPI, Uvicorn |
| Document Processing | BeautifulSoup |
| Text Chunking | LangChain Text Splitters |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | PostgreSQL, pgvector |
| Keyword Search | PostgreSQL Full-Text Search |
| Retrieval | Hybrid Search, RRF |
| LLM | Ollama, Qwen2.5:3b |
| Database Access | SQLAlchemy, Psycopg |
| Configuration | YAML, Python dotenv |
| Logging | Structlog |
| Testing | Pytest |

## Retrieval Evaluation

Retrieval performance is evaluated using a manually labelled dataset of six Amazon UK customer-support questions.

The evaluation measures how effectively the system retrieves relevant document chunks for each question.

| Metric | Result |
|---|---:|
| Precision@5 | **76.67%** |
| Recall@5 | **93.33%** |
| Evaluation Questions | 6 |
| Retrieval Top-K | 5 |

### Evaluation Insights

- **High recall:** The system retrieves most of the relevant document chunks in the evaluation dataset.
- **Room for improvement:** Precision can be improved by reducing irrelevant retrieved chunks.
- **Continuous improvement:** Retrieval performance is being evaluated and refined through hybrid search and relevance filtering.

**Evaluation scope:** These are initial results from a small evaluation dataset. They should not be interpreted as production-level performance or answer accuracy. Further testing with a larger and more diverse dataset is planned.

## Project Structure

```text
enterprise-rag-assistant/
│
├── data/
│   ├── raw/
│   ├── evaluation/
│   └── source_registry.yaml
│
├── database/
│   └── PostgreSQL SQL scripts
│
├── src/
│   ├── api/
│   ├── chunking/
│   ├── embeddings/
│   ├── evaluation/
│   ├── ingestion/
│   ├── llm/
│   ├── prompts/
│   ├── retrieval/
│   ├── utils/
│   ├── vectordb/
│   └── rag_pipeline.py
│
├── tests/
├── config.yaml
├── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/nandhujay91/enterprise-rag-platform.git
cd enterprise-rag-platform
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the database

Install PostgreSQL and pgvector, create the project database and execute the required SQL setup scripts from the `database/` directory.

Configure your local database connection in `.env`, following the format expected by the application.

### 5. Start the LLM

Install Ollama and download the model:

```bash
ollama pull qwen2.5:3b
```

Make sure the Ollama service is running.

### 6. Start the API

```bash
uvicorn main:app --reload
```

Open the API documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Run Tests

```bash
python -m pytest
```

## Future Improvements

- Improve retrieval precision and ranking.
- Expand the evaluation dataset with more business questions.
- Add document update and re-indexing workflows.
- Improve answer-quality evaluation.
- Add application monitoring and performance tracking.
- Containerize and deploy the application.

## Project Scope

This is an independent AI engineering portfolio project using publicly available Amazon UK customer support information.

It is not affiliated with Amazon and does not access private customer accounts or order information.

---

**Focus Areas:** Applied AI | Machine Learning | RAG | LLM Applications | Backend Development | Data Engineering
