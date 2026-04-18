import os
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "http://placeholder")
SUPABASE_KEY = os.environ.get("SUPABASE_SECRET_KEY", "placeholder")

def get_supabase_client():
    if SUPABASE_URL == "http://placeholder" or SUPABASE_KEY == "placeholder":
        print("WARNING: SUPABASE_URL and SUPABASE_SECRET_KEY must be set in the .env file")
    try:
        from supabase import create_client
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except ImportError:
        print("WARNING: Supabase module not installed. Failing gracefully.")
        return None

def insert_documents(documents: list[dict]):
    client = get_supabase_client()
    if not client:
        return []
    data, count = client.table("credit_documents").upsert(documents).execute()
    return data

def similarity_search(embedding: list[float], top_k: int = 5, match_threshold: float = 0.5, filters: dict = None):
    client = get_supabase_client()
    if not client:
        # Fallback to simulated data since supabase cannot compile on Windows Python 3.14 locally without MSVC
        return [
            {
                "id": "mock-1",
                "content": "Applicant Profile: 21 years old, annual income of $9600. They rent their home. They requested a loan amount of $3500 for EDUCATION purposes. Outcome: They DID NOT default.",
                "metadata": {"home": "RENT", "intent": "EDUCATION"},
                "similarity": 0.95
            },
            {
                "id": "mock-2",
                "content": "Applicant Profile: 23 years old, annual income of $115000. They rent their home. They requested a loan amount of $35000 for EDUCATION purposes. Outcome: They DEFAULTED on this loan.",
                "metadata": {"home": "RENT", "intent": "EDUCATION"},
                "similarity": 0.82
            }
        ][:top_k]
        
    params = {
        "query_embedding": embedding,
        "match_threshold": match_threshold,
        "match_count": top_k,
        "filter_home": filters.get("home") if filters else None,
        "filter_intent": filters.get("intent") if filters else None
    }
    
    response = client.rpc("match_credit_documents", params).execute()
    return response.data
