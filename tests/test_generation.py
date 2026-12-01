"""Tests for prompting and answer generation."""
import pytest

from src import llm_client
from src.llm_client import LLMError, generate_answer
from src.prompts import NOT_FOUND, build_messages


def source(text):
    return {"document": "demo_loan_policy.pdf", "page_number": 2, "text": text}


# Fast tests: no model needed

def test_prompt_contains_numbered_sources_and_question():
    messages = build_messages("What is the fee?", [source("Fee A."), source("Fee B.")])
    user = messages[1]["content"]
    assert "[1] (demo_loan_policy.pdf, page 2)\nFee A." in user
    assert "[2]" in user and user.endswith("Question: What is the fee?")
    assert NOT_FOUND in messages[0]["content"]


def test_no_chunks_means_no_model_call(monkeypatch):
    monkeypatch.setattr(llm_client.ollama, "chat", lambda **_: pytest.fail("model was called"))
    assert generate_answer("Anything?", []) == NOT_FOUND


def test_connection_failure_becomes_clear_error(monkeypatch):
    def offline(**_):
        raise ConnectionError

    monkeypatch.setattr(llm_client.ollama, "chat", offline)
    with pytest.raises(LLMError, match="not running"):
        generate_answer("Fee?", [source("Fee A.")])


# Model tests: need the Ollama app running

def test_answer_uses_the_context():
    # 7.3 percent differs from the demo PDF, so it can only come from this source.
    answer = generate_answer(
        "What is the personal loan processing fee?",
        [source("For a personal loan, the processing fee is 7.3 percent "
                "of the sanctioned loan amount.")],
    )
    assert "7.3" in answer


def test_unanswerable_question_is_refused():
    answer = generate_answer(
        "What is the interest rate on fixed deposits?",
        [source("The initial deposit for a Regular Savings Account is Rs. 2,000.")],
    )
    assert "cannot find sufficient information" in answer.lower()