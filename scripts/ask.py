"""Ask a question. Run: python -m scripts.ask "your question" """
import argparse
import sys

from src import config
from src.llm_client import LLMError, generate_answer
from src.retriever import retrieve
from src.vector_store import load_store


def main():
    parser = argparse.ArgumentParser(description="Ask the indexed documents.")
    parser.add_argument("question")
    parser.add_argument("--folder", default="sample", help="folder under data/index")
    args = parser.parse_args()

    try:
        index, chunks = load_store(config.INDEX_DIR / args.folder)
        hits = retrieve(args.question, index, chunks)
        answer = generate_answer(args.question, hits)
    except (FileNotFoundError, ValueError, LLMError) as error:
        sys.exit(f"ERROR: {error}")

    print(f"\nAnswer:\n{answer}\n\nSources given to the model:")
    for number, hit in enumerate(hits, start=1):
        demo = " (fictional demo)" if hit["is_demo"] else ""
        print(f"[{number}] {hit['document']}, page {hit['page_number']}, "
              f"{hit['chunk_id']}, score {hit['score']:.3f}{demo}")


if __name__ == "__main__":
    main()