"""Split page text into overlapping, sentence-aware chunks."""
import re
from dataclasses import dataclass
from pathlib import Path

from src import config
from src.pdf_loader import Page

# Split after . ! ? when a capital or digit follows, but not after "Rs."
# or after a single-digit section number such as "2."
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!Rs\.)(?<!\b\d\.)\s+(?=[A-Z0-9(])")


@dataclass
class Chunk:
    chunk_id: str
    document: str
    page_number: int
    text: str
    word_count: int
    is_demo: bool


def count_words(parts: list[str]) -> int:
    return sum(len(part.split()) for part in parts)


def split_units(text: str, max_words: int) -> list[str]:
    """Sentences, with any over-long sentence cut into word windows."""
    units = []
    for sentence in SENTENCE_END.split(text):
        words = sentence.split()
        for start in range(0, len(words), max_words):
            units.append(" ".join(words[start:start + max_words]))
    return units


def overlap_tail(units: list[str], overlap: int) -> list[str]:
    """The last whole sentences that fit inside the overlap budget."""
    tail: list[str] = []
    for unit in reversed(units):
        if count_words([unit, *tail]) > overlap:
            break
        tail.insert(0, unit)
    return tail


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    chunks, current = [], []
    for unit in split_units(text, chunk_size):
        if current and count_words(current + [unit]) > chunk_size:
            chunks.append(" ".join(current))
            current = overlap_tail(current, overlap)
            # Shrink the overlap if the next sentence would not fit with it.
            while current and count_words(current + [unit]) > chunk_size:
                current.pop(0)
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    pages: list[Page],
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk each page separately so every chunk has exactly one page number."""
    chunks = []
    for page in pages:
        for number, text in enumerate(split_text(page.text, chunk_size, overlap), start=1):
            chunk_id = f"{Path(page.document).stem}-p{page.page_number}-c{number}"
            chunks.append(Chunk(chunk_id, page.document, page.page_number,
                                text, len(text.split()), page.is_demo))
    return chunks