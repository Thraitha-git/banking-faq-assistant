"""Score the assistant on evaluation/questions.json. Run: python -m scripts.evaluate"""
import json
import sys

from src import config
from src.llm_client import LLMError
from src.rag_pipeline import answer_question
from src.vector_store import load_store

QUESTIONS = config.ROOT_DIR / "evaluation" / "questions.json"


def grade(case: dict, result) -> tuple[bool, str]:
    """Answerable: right status, right source, expected text. Unanswerable: refusal."""
    if case["document"] is None:
        return result.status == "not_found", result.status
    if result.status != "answered":
        return False, result.status
    cited = {(s["document"], s["page_number"]) for s in result.sources}
    right_source = (case["document"], case["page"]) in cited
    right_text = case["contains"].lower() in result.answer.lower()
    detail = f"source {'ok' if right_source else 'WRONG'}, text {'ok' if right_text else 'MISSING'}"
    return right_source and right_text, detail


def main():
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    index, chunks = load_store(config.INDEX_DIR / "sample")
    rows, retrieval_hits = [], 0
    for case in cases:
        try:
            result = answer_question(case["question"], index, chunks)
        except LLMError as error:
            sys.exit(f"ERROR: {error}")
        ok, detail = grade(case, result)
        kind = "answerable" if case["document"] else "unanswerable"
        rows.append((kind, ok))
        if case["document"]:  # was the right page among the retrieved chunks?
            retrieval_hits += (case["document"], case["page"]) in {
                (h["document"], h["page_number"]) for h in result.retrieved}
        print(f"{'PASS' if ok else 'FAIL'}  [{kind}] {case['question']}  -> {detail}")

    for kind in ("answerable", "unanswerable"):
        graded = [ok for k, ok in rows if k == kind]
        print(f"\n{kind}: {sum(graded)}/{len(graded)} correct")
    total = sum(1 for k, _ in rows if k == "answerable")
    print(f"retrieval: right page in top {config.TOP_K} for {retrieval_hits}/{total} answerable questions")


if __name__ == "__main__":
    main()