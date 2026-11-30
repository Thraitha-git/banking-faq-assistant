"""Extract text from PDFs, page by page."""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src import config


@dataclass
class Page:
    document: str
    page_number: int  # 1-based position in the PDF file
    text: str
    is_demo: bool


def clean_text(raw: str) -> str:
    """Drop header/footer lines and collapse the PDF's hard line breaks."""
    lines = (line.strip() for line in raw.splitlines())
    kept = [
        line for line in lines
        if line and not any(re.match(p, line) for p in config.BOILERPLATE_PATTERNS)
    ]
    return " ".join(" ".join(kept).split())


def load_pdf(path: Path) -> tuple[list[Page], list[str]]:
    """Return (pages, warnings). A bad file or page never stops the whole run."""
    pages, warnings = [], []
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            return [], [f"{path.name}: password-protected, skipped"]
        total = len(reader.pages)
    except Exception as error:  # pypdf can raise many types for damaged files
        return [], [f"{path.name}: could not open ({type(error).__name__}: {error})"]

    is_demo = False
    for number in range(1, total + 1):
        try:
            raw = reader.pages[number - 1].extract_text() or ""
        except Exception as error:
            warnings.append(f"{path.name} page {number}: extraction failed ({error})")
            continue
        is_demo = is_demo or config.DEMO_MARKER in raw
        text = clean_text(raw)
        if not text:
            warnings.append(f"{path.name} page {number}: no text (blank or scanned), skipped")
            continue
        pages.append(Page(path.name, number, text, is_demo))
    return pages, warnings


def load_folder(folder: Path) -> tuple[list[Page], list[str]]:
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() == ".pdf")
    if not files:
        return [], [f"no PDF files found in {folder}"]
    pages, warnings = [], []
    for path in files:
        file_pages, file_warnings = load_pdf(path)
        pages.extend(file_pages)
        warnings.extend(file_warnings)
    return pages, warnings