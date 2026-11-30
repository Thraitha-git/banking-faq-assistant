"""Build, save and load the FAISS index."""
import json
from pathlib import Path

import faiss
import numpy as np

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """Exact inner-product search; equals cosine similarity for unit vectors."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_store(index, chunks: list[dict], folder: Path) -> None:
    """Row i of the index must describe chunks[i]."""
    if index.ntotal != len(chunks):
        raise ValueError("index and chunks have different lengths")
    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / INDEX_FILE))
    (folder / CHUNKS_FILE).write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_store(folder: Path):
    """Return (index, chunks)."""
    index_path, chunks_path = folder / INDEX_FILE, folder / CHUNKS_FILE
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"no index in {folder}; run: python -m scripts.ingest")
    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise ValueError("index and chunks are out of sync; run ingest again")
    return index, chunks