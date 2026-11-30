"""Phase 0 health check. Run from the project root: python -m scripts.verify_setup"""
import sys

from src import config


def check_python():
    assert (3, 12) <= sys.version_info[:2] <= (3, 14), f"expected 3.12-3.14, found {sys.version.split()[0]}"
    assert sys.prefix != sys.base_prefix, "virtual environment is not active"
    return sys.version.split()[0]


def check_pdfs():
    from pypdf import PdfReader

    files = sorted(config.SAMPLE_DIR.glob("*.pdf"))
    assert files, "no PDFs in data/sample"
    pages = 0
    for path in files:
        for page in PdfReader(path).pages:
            assert page.extract_text().strip(), f"empty page in {path.name}"
            pages += 1
    return f"{len(files)} files, {pages} pages"


def check_embeddings_and_faiss():
    import faiss
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    texts = ["How do I open a savings account?", "The weather is sunny today."]
    vectors = model.encode(texts, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine here
    index.add(vectors)
    query = model.encode(["Steps to start a new bank account"], normalize_embeddings=True)
    _, ids = index.search(query, 1)
    assert ids[0][0] == 0, "nearest result was the unrelated sentence"
    return f"dimension {vectors.shape[1]}, nearest match correct"


def check_streamlit():
    import streamlit

    return streamlit.__version__


def check_ollama():
    import ollama

    names = [m.model for m in ollama.list().models]
    assert config.OLLAMA_MODEL in names, f"model missing; run: ollama pull {config.OLLAMA_MODEL}"
    reply = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: ready"}],
    )
    return f"{config.OLLAMA_MODEL} replied: {reply.message.content.strip()}"


CHECKS = [
    ("Python and venv", check_python),
    ("Sample PDFs", check_pdfs),
    ("Embeddings + FAISS", check_embeddings_and_faiss),
    ("Streamlit", check_streamlit),
    ("Ollama", check_ollama),
]


def main():
    failed = 0
    for name, check in CHECKS:
        try:
            print(f"[PASS] {name}: {check()}", flush=True)
        except Exception as error:  # report every failure, don't stop at the first
            failed += 1
            print(f"[FAIL] {name}: {type(error).__name__}: {error}", flush=True)
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
