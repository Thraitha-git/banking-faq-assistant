"""Tests for the pipeline's checks. Search and model are replaced, so they are fast."""
import pytest

from src import rag_pipeline
from src.prompts import NOT_FOUND

HITS = [{"chunk_id": "a", "score": 0.7}, {"chunk_id": "b", "score": 0.5}]


def run(monkeypatch, reply, hits=HITS):
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda *_: hits)
    monkeypatch.setattr(rag_pipeline, "generate_answer", lambda *_: reply)
    return rag_pipeline.answer_question("question", None, [])


@pytest.mark.parametrize("hits", [[], [{"chunk_id": "a", "score": 0.1}]])
def test_weak_retrieval_skips_the_model(monkeypatch, hits):
    monkeypatch.setattr(rag_pipeline, "retrieve", lambda *_: hits)
    monkeypatch.setattr(rag_pipeline, "generate_answer",
                        lambda *_: pytest.fail("model was called"))
    assert rag_pipeline.answer_question("question", None, []).status == "not_found"


def test_mixed_answer_and_refusal_becomes_clean_refusal(monkeypatch):
    result = run(monkeypatch, f"The fee is 7 percent [1]. {NOT_FOUND}")
    assert (result.status, result.answer, result.sources) == ("not_found", NOT_FOUND, [])


@pytest.mark.parametrize("reply,expected", [
    ("The fee is 1.5 percent [2].", ["b"]),
    ("Both apply [1, 2].", ["a", "b"]),
])
def test_only_cited_sources_are_returned(monkeypatch, reply, expected):
    result = run(monkeypatch, reply)
    assert result.status == "answered"
    assert [s["chunk_id"] for s in result.sources] == expected


@pytest.mark.parametrize("reply", ["No citation here.", "Invented source [9]."])
def test_bad_citations_are_not_shown_as_answers(monkeypatch, reply):
    result = run(monkeypatch, reply)
    assert result.status == "unverified"
    assert result.answer == rag_pipeline.UNVERIFIED