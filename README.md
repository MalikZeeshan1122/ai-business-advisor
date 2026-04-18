# AI Credit Risk Advisor (RAG Engine)

A production-style **Retrieval-Augmented Generation (RAG) System** that forecasts loan defaults by semantically comparing prospective applicants against a historical benchmark dataset. Currently engineered to process the Kaggle *Credit Risk Analysis* dataset containing over 32,000 real-world loan profiles.

## Core Architecture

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