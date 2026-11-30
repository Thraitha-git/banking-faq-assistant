"""The demo PDFs must be readable and clearly labelled as fictional."""
import pytest
from pypdf import PdfReader

from src import config

PDFS = sorted(config.SAMPLE_DIR.glob("*.pdf"))


def test_six_sample_documents_exist():
    assert len(PDFS) == 6


@pytest.mark.parametrize("path", PDFS, ids=lambda p: p.name)
def test_every_page_has_text_and_label(path):
    for page in PdfReader(path).pages:
        text = page.extract_text()
        assert "FICTIONAL - FOR DEMONSTRATION ONLY" in text
        assert len(text) > 300
