import logging
from typing import List, Dict, Any, Optional

from embeddings.embedder import get_embedding
from embeddings.vector_db import similarity_search
from rag.reranker import re_rank_documents

logger = logging.getLogger(__name__)

def retrieve_context(query: str, filters: Optional[Dict[str, Any]] = None, top_k: int = 5, use_reranker: bool = False) -> List[Dict[str, Any]]:
    """
    Given a raw text query (applicant profile) and categorical metadata filters,
    retrieves the Top-K most mathematically similar historical profiles from the vector database.
    
    Args:
        query (str): The natural language applicant profile to trace against history.
        filters (Optional[Dict[str, Any]], optional): Explicit metadata fields to force-filter (e.g. 'home' or 'intent'). Defaults to None.
        top_k (int, optional): Number of historical references to return to the LLM. Defaults to 5.
        use_reranker (bool, optional): Whether to pull a larger dataset and narrow it dynamically using CrossEncoders. Defaults to False.

    Returns:
        List[Dict[str, Any]]: A list of retrieved dictionary objects representing similar business scenarios.
    """
    logger.info(f"Initiating Retrieval... Target: Top-K={top_k}, Filters Applied: {filters}")
    
    # 1. Generate query embedding matrix
    query_vector = get_embedding(query)
    
    # 2. Retrieve from Vector DB with metadata filtering
    target_k = (top_k * 2) if use_reranker else top_k
    logger.info(f"Executing Vector Search with target retrieval count {target_k}")
    
    results = similarity_search(
        embedding=query_vector,
        top_k=target_k,
        match_threshold=0.2, 
        filters=filters
    )
    
    if not results:
        logger.warning("Vector search returned zero matches for the provided query and filters.")
        return []

    logger.info(f"Successfully retrieved {len(results)} base RAG documents.")

    # 3. Apply Re-ranking pipeline
    if use_reranker:
        results = re_rank_documents(query, results, top_k=top_k)
        
    return results
