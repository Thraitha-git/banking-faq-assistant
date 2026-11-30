"""Turn text into vectors with Sentence-Transformers."""
from functools import lru_cache

import numpy as np

from src import config


@lru_cache(maxsize=1)
def get_model():
    """Load the model once and reuse it."""
    from sentence_transformers import SentenceTransformer  # slow import

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return one unit-length vector per text, shape (len(texts), 384)."""
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("texts must be a non-empty list of non-blank strings")
    vectors = get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vectors.astype("float32")  # the type FAISS expects