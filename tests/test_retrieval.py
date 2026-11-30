"""Tests for the FAISS store and the retriever."""
from dataclasses import asdict

import numpy as np
import pytest

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_texts
from src.pdf_loader import load_folder
from src.retriever import retrieve
from src.vector_store import build_index, load_store, save_store

VECTORS = np.eye(3, dtype="float32")
CHUNKS = [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}]


@pytest.fixture(scope="module")
def sample_store():
    pages, _ = load_folder(config.SAMPLE_DIR)
    chunks = [asdict(c) for c in chunk_pages(pages)]
    return build_index(embed_texts([c["text"] for c in chunks])), chunks


def test_save_and_load_roundtrip(tmp_path):
    save_store(build_index(VECTORS), CHUNKS, tmp_path)
    index, chunks = load_store(tmp_path)
    assert index.ntotal == 3 and chunks == CHUNKS
    _, ids = index.search(VECTORS[1:2], 1)
    assert ids[0][0] == 1


def test_mismatched_lengths_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        save_store(build_index(VECTORS), CHUNKS[:2], tmp_path)


def test_missing_index_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_store(tmp_path)


@pytest.mark.parametrize("question,document,page", [
    ("What is the processing fee for a personal loan?", "demo_loan_policy.pdf", 2),
    ("I lost my ATM card, what should I do?", "demo_debit_card_policy.pdf", 2),
    ("How often is KYC updated for high-risk customers?", "demo_kyc_policy.pdf", 2),
    ("The ATM took money from my account but gave no cash", "demo_refunds_policy.pdf", 1),
    ("What is the daily limit for internet banking transfers?", "demo_transactions_policy.pdf", 1),
    ("What documents do I need to open an account?", "demo_account_opening_policy.pdf", 1),
])
def test_expected_page_is_in_top_results(sample_store, question, document, page):
    index, chunks = sample_store
    found = {(h["document"], h["page_number"]) for h in retrieve(question, index, chunks)}
    assert (document, page) in found


def test_results_are_ranked_and_limited(sample_store):
    index, chunks = sample_store
    hits = retrieve("debit card fee", index, chunks, top_k=500)
    scores = [h["score"] for h in hits]
    assert len(hits) == len(chunks)
    assert scores == sorted(scores, reverse=True)