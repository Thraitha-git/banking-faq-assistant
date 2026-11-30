"""Build the search index from PDFs. Run: python -m scripts.ingest"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_texts
from src.pdf_loader import load_folder
from src.vector_store import build_index, save_store


def main():
    parser = argparse.ArgumentParser(description="Extract, chunk, embed and index PDFs.")
    parser.add_argument("--input", type=Path, default=config.SAMPLE_DIR)
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()

    pages, warnings = load_folder(args.input)
    for warning in warnings:
        print(f"WARNING: {warning}")

    try:
        chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    except ValueError as error:
        sys.exit(f"ERROR: {error}")
    if not chunks:
        sys.exit("ERROR: no chunks produced; nothing was saved")

    vectors = embed_texts([chunk.text for chunk in chunks])
    # One output folder per input folder, so demo and real documents never mix.
    folder = config.INDEX_DIR / args.input.resolve().name
    save_store(build_index(vectors), [asdict(c) for c in chunks], folder)
    print(f"Pages: {len(pages)}   Chunks: {len(chunks)}   Saved to: {folder}")


if __name__ == "__main__":
    main()