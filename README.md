# AI Credit Risk Advisor (RAG Engine)

![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Python](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python&logoColor=white)
![Anthropic](https://img.shields.io/badge/Anthropic_Claude-150418?style=for-the-badge&logo=anthropic&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)

A production-style **Retrieval-Augmented Generation (RAG) System** that forecasts loan defaults by semantically comparing prospective applicants against a historical benchmark dataset. Currently engineered to process the [Kaggle *Credit Risk Analysis* Dataset](https://www.kaggle.com/datasets/nanditapore/credit-risk-analysis/code) containing over 32,000 real-world loan profiles.

## System Architecture

```mermaid
flowchart TD
    %% Define Styles
    classDef client fill:#2d3748,stroke:#4a5568,stroke-width:2px,color:#fff
    classDef api fill:#2b6cb0,stroke:#63b3ed,stroke-width:2px,color:#fff
    classDef rag fill:#2c7a7b,stroke:#4fd1c5,stroke-width:2px,color:#fff
    classDef data fill:#c05621,stroke:#fbd38d,stroke-width:2px,color:#fff
    classDef llm fill:#553c9a,stroke:#b794f4,stroke-width:2px,color:#fff

    subgraph "Client Layer"
        User(["User / Frontend"]):::client
    end

    subgraph "API Layer (FastAPI)"
        Endpoint["POST /analyze-credit-risk"]:::api
        Validator["Pydantic Schema Validation"]:::api
    end

    subgraph "Retrieval Layer (RAG)"
        Embedder["Dense Embedder (MiniLM-L6-v2)"]:::rag
        Retriever["Vector Similarity Retriever"]:::rag
    end

    subgraph "Data Layer (Supabase)"
        DB[("Supabase pgvector\n(Credit Profiles)")]:::data
    end

    subgraph "LLM Intelligence Layer"
        PromptBuilder["Prompt Structuring Engine"]:::llm
        Claude["Anthropic Claude 3.5\n(Tool Use Enforced)"]:::llm
    end

    %% Workflows
    User -- "JSON Payload (Age, Income, Home, Intent)" --> Endpoint
    Endpoint -- "Validates Payload" --> Validator
    Validator -- "Applicant Narrative" --> Embedder
    Embedder -- "384-dimensional Vector" --> Retriever
    Retriever -- "Top-K Search + Metadata Filters" --> DB
    DB -- "Similar Historical Case Studies" --> Retriever
    Retriever -- "RAG Context" --> PromptBuilder
    Validator -- "User Context" --> PromptBuilder
    PromptBuilder -- "System Prompt + Context" --> Claude
    Claude -- "Structured JSON (Summary, Insights, Actions)" --> Endpoint
    Endpoint -- "REST API Response" --> User
```

## Core Infrastructure

This project handles the complete RAG lifecycle:
1. **Data Ingestion (`data_pipeline/ingestion.py`)**: Seamlessly downloads the historical dataset via `kagglehub`, loops through tabular rows (Age, Income, Home status, Default Outcome), and transforms them into natural language narrative paragraphs.
2. **Embeddings & Vector Store (`embeddings/`)**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to mathematically convert the narratives into 384-dimensional vectors. Vectors are pushed to **Supabase pgvector**, appending critical categorical metadata (rent/own status, loan intent) for downstream filtering.
   - *Fail-Safe Mode*: Custom graceful failovers are implemented avoiding C++ PyIceberg compilation blocking on local Windows environments. If Supabase fails to initialize, the system seamlessly defaults to an offline mock-retrieval matrix so the endpoint still functions.
3. **Retrieval (`rag/retriever.py`)**: Executes Top-K retrieval against the Vector Database using rigorous metadata filtering constraints.
4. **LLM Connection (`llm/claude_client.py`)**: Anthropic Claude 3.5 Sonnet operates strictly as a `CREDIT_RISK_ANALYST`. Tool Use (Structured Outputs) is enforced so the LLM must return its analysis formatted cleanly as JSON (Summary, Insights, Actions).
5. **REST API (`api/main.py`)**: FastAPI application exposing `POST /analyze-credit-risk`, using rigorous `Pydantic` schemas representing an applicant.

## Getting Started: Local Setup

### 1. Requirements

Ensure you are working in a Python environment compatible with PyTorch/Tensorflow compiled wheels (typically Python 3.10 - 3.12 on Windows).

```bash
pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file in the root directory:
```
ANTHROPIC_API_KEY="your_claude_api_key"

# Optional: Disable fail-safe mode by providing real Supabase credentials
SUPABASE_URL="your_supabase_project_url"
SUPABASE_SECRET_KEY="your_supabase_service_key"
```

### 3. Running the API Server

Launch the complete FastAPI suite:
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Then simply point your browser to `http://127.0.0.1:8000/docs`. You can hit the "Try It Out" button on the **POST** endpoint and submit an applicant payload. 

### 4. Running the Failsafe Demo

If you want to immediately see how the Semantic RAG parsing works *without* booting the web server or connecting real API keys, run the direct terminal demonstration:
```bash
python practical_run.py
```

## Example API Payload

**POST `http://127.0.0.1:8000/analyze-credit-risk`**

```json
{
  "age": 22,
  "income": 55000,
  "home": "RENT",
  "emp_length": 3.0,
  "intent": "EDUCATION",
  "amount": 25000
}
```
*Depending on the RAG context fetched, Claude will return structured data outlining past default rates for profiles matching this exact signature.*