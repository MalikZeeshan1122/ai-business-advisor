from embeddings.embedder import get_embedding
from embeddings.vector_db import similarity_search
from rag.reranker import re_rank_documents

def retrieve_context(query: str, filters: dict = None, top_k: int = 5, use_reranker: bool = False):
    """
    Given a query (e.g. credit risk profile text) and filters (home, intent), 
    retrieve top k similar historical profiles.
    """
    # 1. Generate query embedding
    query_vector = get_embedding(query)
    
    # 2. Retrieve from Vector DB with metadata filtering
    results = similarity_search(
        embedding=query_vector,
        top_k=top_k * 2 if use_reranker else top_k,
        match_threshold=0.2, 
        filters=filters
    )
    
    if not results:
        return []

    # 3. Apply Re-ranking (optional)
    if use_reranker:
        results = re_rank_documents(query, results, top_k=top_k)
        
    return results
