"""Tests for PDF extraction and chunking."""
import pytest
from pypdf import PdfWriter

from src import config
from src.chunker import chunk_pages, split_text
from src.pdf_loader import load_folder, load_pdf

TEXT = " ".join(f"Sentence number {i} has exactly six words." for i in range(1, 9))


@pytest.fixture(scope="module")
def sample_chunks():
    pages, warnings = load_folder(config.SAMPLE_DIR)
    assert warnings == []
    assert len(pages) == 12
    return chunk_pages(pages)


def test_chunks_respect_size_and_overlap():
    chunks = split_text(TEXT, chunk_size=21, overlap=7)
    assert all(len(c.split()) <= 21 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        last_sentence = "Sentence" + left.split("Sentence")[-1].rstrip()
        assert right.startswith(last_sentence)


def test_zero_overlap_loses_and_repeats_nothing():
    assert " ".join(split_text(TEXT, 21, 0)) == TEXT


def test_long_sentence_is_cut():
    chunks = split_text("word " * 50, chunk_size=20, overlap=5)
    assert [len(c.split()) for c in chunks] == [20, 20, 10]


def test_amounts_and_section_numbers_stay_together():
    chunks = split_text("2. Fees apply. The fee is Rs. 500 per card.", 8, 0)
    assert chunks == ["2. Fees apply.", "The fee is Rs. 500 per card."]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        split_text(TEXT, size, overlap)


def test_metadata(sample_chunks):
    ids = [c.chunk_id for c in sample_chunks]
    assert len(ids) == len(set(ids))
    for c in sample_chunks:
        assert c.document.endswith(".pdf")
        assert c.page_number in (1, 2)
        assert c.is_demo
        assert config.DEMO_MARKER not in c.text
        assert c.word_count <= config.CHUNK_SIZE


def test_known_fact_has_correct_page(sample_chunks):
    hits = {(c.document, c.page_number) for c in sample_chunks
            if "processing fee is 1.5 percent" in c.text}
    assert hits == {("demo_loan_policy.pdf", 2)}


def test_blank_page_is_reported(tmp_path):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)
    pages, warnings = load_pdf(path)
    assert pages == [] and "no text" in warnings[0]


def test_corrupt_file_is_reported(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    pages, warnings = load_pdf(path)
    assert pages == [] and "could not open" in warnings[0]


def test_chunks_fit_embedding_model(sample_chunks):
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
    longest = max(len(tokenizer(c.text)["input_ids"]) for c in sample_chunks)
    assert longest <= 256