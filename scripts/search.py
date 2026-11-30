"""Search the index. Run: python -m scripts.search "your question" """
import argparse
import sys

from src import config
from src.retriever import retrieve
from src.vector_store import load_store


def main():
    parser = argparse.ArgumentParser(description="Search the indexed documents.")
    parser.add_argument("question")
    parser.add_argument("--folder", default="sample", help="folder under data/index")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    try:
        index, chunks = load_store(config.INDEX_DIR / args.folder)
        results = retrieve(args.question, index, chunks, args.top_k)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"ERROR: {error}")

    for hit in results:
        print(f"{hit['score']:.3f}  {hit['document']}  page {hit['page_number']}  [{hit['chunk_id']}]")
        print(f"       {hit['text'][:110]}...")


if __name__ == "__main__":
    main()