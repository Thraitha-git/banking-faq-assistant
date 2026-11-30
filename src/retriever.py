"""Find the chunks most similar to a question."""
from src import config
from src.embedder import embed_texts


def retrieve(question: str, index, chunks: list[dict], top_k: int = config.TOP_K) -> list[dict]:
    """Return up to top_k chunks, best first, each with a 'score'."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    query = embed_texts([question])
    scores, ids = index.search(query, min(top_k, index.ntotal))
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]