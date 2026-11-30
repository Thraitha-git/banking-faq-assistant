"""Rank chunks against a question. Run: python -m scripts.try_embeddings "question" """
import json
import sys

from src import config
from src.embedder import embed_texts


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m scripts.try_embeddings "your question"')
    path = config.INDEX_DIR / "sample" / "chunks.json"
    if not path.exists():
        sys.exit("chunks.json not found; run: python -m scripts.ingest")

    chunks = json.loads(path.read_text(encoding="utf-8"))
    chunk_vectors = embed_texts([chunk["text"] for chunk in chunks])
    question_vector = embed_texts([sys.argv[1]])[0]

    scores = chunk_vectors @ question_vector  # cosine similarity per chunk
    for i in scores.argsort()[::-1][:3]:
        print(f"{scores[i]:.3f}  {chunks[i]['chunk_id']}")
        print(f"       {chunks[i]['text'][:110]}...")


if __name__ == "__main__":
    main()