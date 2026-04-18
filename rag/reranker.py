def re_rank_documents(query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
    """
    Stub for a re-ranking algorithm.
    In a production setting, you would use a CrossEncoder (e.g. from sentence-transformers)
    to accurately score the pairs (query, doc_content).
    
    For now, we just return the simple top_k from the vector DB.
    """
    # Sort by the 'similarity' score returned by Supabase, descending
    sorted_docs = sorted(documents, key=lambda x: x.get('similarity', 0), reverse=True)
    return sorted_docs[:top_k]
