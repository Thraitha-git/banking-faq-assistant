"""Tests for the embedding model."""
import numpy as np
import pytest

from src.embedder import embed_texts


def test_shape_type_and_unit_length():
    vectors = embed_texts(["Open an account", "Block my card"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_similar_meaning_scores_higher():
    question, similar, unrelated = embed_texts([
        "How do I open a savings account?",
        "Steps to start a new bank account",
        "The weather is sunny today.",
    ])
    assert question @ similar > question @ unrelated


@pytest.mark.parametrize("texts", [[], [""], ["valid", "   "]])
def test_blank_input_is_rejected(texts):
    with pytest.raises(ValueError):
        embed_texts(texts)