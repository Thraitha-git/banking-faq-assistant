"""Build the search index from PDFs. Run: python -m scripts.ingest"""
import argparse
import sys
from pathlib import Path

from src import config
from src.indexer import build_from_folder


def main():
    parser = argparse.ArgumentParser(description="Extract, chunk, embed and index PDFs.")
    parser.add_argument("--input", type=Path, default=config.SAMPLE_DIR)
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    # One output folder per input folder, so demo and real documents never mix.
    folder = config.INDEX_DIR / args.input.resolve().name
    try:
        pages, count, warnings = build_from_folder(
            args.input, folder, args.chunk_size, args.overlap
        )
    except ValueError as error:
        sys.exit(f"ERROR: {error}")

    for warning in warnings:
        print(f"WARNING: {warning}")
    print(f"Pages: {pages}   Chunks: {count}   Saved to: {folder}")


if __name__ == "__main__":
    main()