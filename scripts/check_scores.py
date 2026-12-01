"""Show best search scores, to choose MIN_SCORE. Run: python -m scripts.check_scores"""
from src import config
from src.retriever import retrieve
from src.vector_store import load_store

QUESTIONS = {
    "ANSWERABLE": [
        "What is the processing fee for a personal loan?",
        "I lost my ATM card, what should I do?",
        "How long is a cheque valid?",
        "What is the minimum balance for a savings account?",
        "My KYC is overdue. What happens?",
        "Can I use my card abroad?",
    ],
    "NOT IN DOCUMENTS": [
        "What is the interest rate on fixed deposits?",
        "How do I apply for a credit card?",
        "What is the weather today?",
        "Who won the cricket match?",
    ],
}


def main():
    index, chunks = load_store(config.INDEX_DIR / "sample")
    for group, questions in QUESTIONS.items():
        print(f"\n{group} (cut-off {config.MIN_SCORE})")
        for question in questions:
            print(f"  {retrieve(question, index, chunks, 1)[0]['score']:.3f}  {question}")


if __name__ == "__main__":
    main()