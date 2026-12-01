"""Build a search index from a folder of PDFs. Used by ingest.py and app.py."""
from dataclasses import asdict
from pathlib import Path

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_texts
from src.pdf_loader import load_folder
from src.vector_store import CHUNKS_FILE, INDEX_FILE, build_index, save_store


def build_from_folder(
    source: Path,
    target: Path,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> tuple[int, int, list[str]]:
    """Return (page count, chunk count, warnings)."""
    pages, warnings = load_folder(source)
    chunks = chunk_pages(pages, chunk_size, overlap)
    if not chunks:
        # Remove any old index so outdated documents can't be searched by mistake.
        for name in (INDEX_FILE, CHUNKS_FILE):
            (target / name).unlink(missing_ok=True)
        raise ValueError("no text could be indexed. " + "; ".join(warnings))
    vectors = embed_texts([chunk.text for chunk in chunks])
    save_store(build_index(vectors), [asdict(c) for c in chunks], target)
    return len(pages), len(chunks), warnings


def save_uploads(files: list[tuple[str, bytes]], folder: Path) -> None:
    """Replace the folder's PDFs with the uploaded ones."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*"):
        if old.suffix.lower() == ".pdf":
            old.unlink()
    for name, content in files:
        (folder / Path(name).name).write_bytes(content)  # .name drops any path