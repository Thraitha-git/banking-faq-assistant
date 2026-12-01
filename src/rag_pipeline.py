"""Connect retrieval and generation, and check the answer before showing it."""
import re
from dataclasses import dataclass, field

from src import config
from src.llm_client import generate_answer
from src.prompts import NOT_FOUND
from src.retriever import retrieve

UNVERIFIED = ("I could not produce a properly cited answer. "
              "Please check the retrieved passages directly.")
REFUSAL_PHRASE = "cannot find sufficient information"
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]


@dataclass
class Result:
    status: str  # "answered", "not_found" or "unverified"
    answer: str
    sources: list[dict] = field(default_factory=list)    # cited chunks only
    retrieved: list[dict] = field(default_factory=list)  # everything searched up


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for group in CITATION.findall(answer) for n in group.split(",")})


def answer_question(question: str, index, chunks: list[dict]) -> Result:
    hits = retrieve(question, index, chunks)
    if not hits or hits[0]["score"] < config.MIN_SCORE:
        return Result("not_found", NOT_FOUND, retrieved=hits)

    answer = generate_answer(question, hits)
    if REFUSAL_PHRASE in answer.lower():  # also catches "answer + refusal" mixes
        return Result("not_found", NOT_FOUND, retrieved=hits)

    numbers = cited_numbers(answer)
    if not numbers or any(not 1 <= n <= len(hits) for n in numbers):
        return Result("unverified", UNVERIFIED, retrieved=hits)

    sources = [{**hits[n - 1], "number": n} for n in numbers]
    return Result("answered", answer, sources, hits)