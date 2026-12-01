"""Ask a question. Run: python -m scripts.ask "your question" """
import argparse
import sys

from src import config
from src.llm_client import LLMError
from src.rag_pipeline import answer_question
from src.vector_store import load_store


def describe(hit: dict) -> str:
    demo = " (fictional demo)" if hit["is_demo"] else ""
    return (f"{hit['document']}, page {hit['page_number']}, "
            f"{hit['chunk_id']}, score {hit['score']:.3f}{demo}")


def main():
    parser = argparse.ArgumentParser(description="Ask the indexed documents.")
    parser.add_argument("question")
    parser.add_argument("--folder", default="sample", help="folder under data/index")
    args = parser.parse_args()

    try:
        index, chunks = load_store(config.INDEX_DIR / args.folder)
        result = answer_question(args.question, index, chunks)
    except (FileNotFoundError, ValueError, LLMError) as error:
        sys.exit(f"ERROR: {error}")

    print(f"\n[{result.status}]\n{result.answer}")
    if result.status == "answered":
        print("\nSources:")
        for hit in result.sources:
            print(f"[{hit['number']}] {describe(hit)}")
    elif result.status == "unverified":
        print("\nRetrieved passages:")
        for hit in result.retrieved:
            print(f"- {describe(hit)}\n  {hit['text']}")


if __name__ == "__main__":
    main()