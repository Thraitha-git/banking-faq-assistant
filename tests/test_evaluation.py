"""The evaluation set must be well-formed and its facts must exist in the PDFs."""
import json

import pytest

from scripts.evaluate import QUESTIONS, grade
from src import config
from src.chunker import chunk_pages
from src.pdf_loader import load_folder
from src.rag_pipeline import Result

CASES = json.loads(QUESTIONS.read_text(encoding="utf-8"))
ANSWERABLE = [c for c in CASES if c["document"]]


@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c["question"][:40])
def test_expected_text_is_on_the_expected_page(case):
    pages, _ = load_folder(config.SAMPLE_DIR)
    page = next(p for p in pages if (p.document, p.page_number) == (case["document"], case["page"]))
    assert case["contains"].lower() in page.text.lower()


def test_set_has_both_kinds_of_question():
    assert len(ANSWERABLE) >= 10 and len(CASES) - len(ANSWERABLE) >= 5


def test_grading_rules():
    source = {"document": "demo_loan_policy.pdf", "page_number": 2}
    case = {"document": "demo_loan_policy.pdf", "page": 2, "contains": "1.5"}
    assert grade(case, Result("answered", "It is 1.5 percent [1].", [source]))[0]
    assert not grade(case, Result("answered", "It is 9 percent [1].", [source]))[0]
    assert not grade(case, Result("not_found", "x"))[0]
    assert grade({"document": None}, Result("not_found", "x"))[0]
    assert not grade({"document": None}, Result("answered", "x", [source]))[0]