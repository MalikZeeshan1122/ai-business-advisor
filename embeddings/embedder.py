import os

# Lazy load model
_model = None

def get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            # Use a lightweight embedding model that runs locally for this demo.
            MODEL_NAME = "all-MiniLM-L6-v2"
            _model = SentenceTransformer(MODEL_NAME)
        except ImportError:
            print("WARNING: sentence-transformers not installed. Using dummy embeddings.")
            return None
    return _model

def get_embedding(text: str) -> list[float]:
    """
    Generate an embedding vector for the provided text.
    """
    model = get_model()
    if model is None:
        # Fallback to dummy 384-dim vector for testing if pytorch is incompatible
        import random
        random.seed(len(text))
        return [random.uniform(-1, 1) for _ in range(384)]
        
    embedding = model.encode(text).tolist()
    return embedding

def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a batch of strings.
    """
    model = get_model()
    if model is None:
        import random
        return [[random.uniform(-1, 1) for _ in range(384)] for t in texts]
        
    embeddings = model.encode(texts).tolist()
    return embeddings
