"""Turn a folder of PDFs into chunks.json. Run: python -m scripts.ingest"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src import config
from src.chunker import chunk_pages
from src.pdf_loader import load_folder


def main():
    parser = argparse.ArgumentParser(description="Extract and chunk PDF documents.")
    parser.add_argument("--input", type=Path, default=config.SAMPLE_DIR)
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--show", type=int, default=3, help="chunks to preview")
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

    # One output folder per input folder, so demo and real documents never mix.
    output = config.INDEX_DIR / args.input.resolve().name / "chunks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Pages with text: {len(pages)}   Chunks: {len(chunks)}   Saved: {output}")
    for chunk in chunks[:args.show]:
        print(json.dumps(asdict(chunk), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()