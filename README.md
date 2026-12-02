# Banking FAQ & Policy Assistant (RAG)

A local retrieval-augmented generation (RAG) assistant that answers questions
from banking policy PDFs, cites the file and page, and says so when the
documents don't contain the answer.

> **The PDFs in `data/sample/` are fictional.** They describe an invented
> "Example Demo Bank". Their rules and figures are made up and are not real
> banking policy.

## How it works

    Ingest:  PDF -> page text -> chunks -> embeddings -> FAISS index + chunk metadata
    Query:   question -> embedding -> top-3 search -> grounded prompt -> Ollama
             -> checks (relevance cut-off, refusal, citations) -> answer + sources

| Step | Implementation |
|---|---|
| PDF text | pypdf, page by page, headers and footers removed |
| Chunking | Sentence-aware, 80 words with 25-word overlap, one page per chunk |
| Embeddings | Sentence-Transformers `all-MiniLM-L6-v2` (384 dimensions, normalized) |
| Vector search | FAISS `IndexFlatIP` (exact; equals cosine similarity) |
| Answering | Local Ollama model `llama3.2:3b`, temperature 0, answer only from sources |
| Checks | Similarity cut-off, refusal detection, citation validation |
| Interface | Streamlit chat app with PDF upload |

## Requirements

- Python 3.12 to 3.14
- [Ollama](https://ollama.com) with `llama3.2:3b` (about 2 GB download)
- About 8 GB RAM recommended

## Setup (Windows, PowerShell)

    py -3.14 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ollama pull llama3.2:3b

The first run downloads the embedding model, so it needs internet access.

## Run

    python -m scripts.verify_setup      # checks the environment
    python -m scripts.ingest            # indexes the demo PDFs
    streamlit run app.py --server.address localhost

Command line:

    python -m scripts.ask "What is the processing fee for a personal loan?"
    python -m scripts.search "lost debit card" --top-k 5
    python -m scripts.ingest --input data/raw     # your own PDFs
    python -m scripts.check_scores                # best search score per sample question
    python -m scripts.evaluate                    # scores the evaluation set

## Tests

    pytest -q

Most tests need no model. `test_generation.py` and `scripts.evaluate` need Ollama running.

## Evaluation

`evaluation/questions.json` holds 10 answerable and 5 unanswerable questions
written by the project author against the fictional documents.

| Measure | Result |
|---|---|
| Answerable questions answered correctly, with the right source | 10 / 10 |
| Unanswerable questions refused | 5 / 5 |
| Right page among the top 3 retrieved chunks | 10 / 10 |

This is a small, author-written set with wording close to the documents. It
shows the pipeline works; it does not measure accuracy on arbitrary questions.

## Project structure

    app.py                  Streamlit chat interface
    src/config.py           Paths, model names, chunking and retrieval settings
    src/pdf_loader.py       PDF text extraction
    src/chunker.py          Sentence-aware chunking with metadata
    src/embedder.py         Sentence-Transformers embeddings
    src/vector_store.py     FAISS index save and load
    src/indexer.py          Builds an index from a folder of PDFs
    src/retriever.py        Top-k search
    src/prompts.py          Prompt templates
    src/llm_client.py       Ollama client
    src/rag_pipeline.py     Retrieval, generation and answer checks
    scripts/                Command-line tools
    tests/                  Automated tests
    evaluation/             Evaluation questions
    data/sample/            Fictional demo PDFs (committed)
    data/raw/               Your own PDFs (not committed)
    data/index/             Generated indexes (not committed)

## Limitations

- No OCR: scanned PDFs are not read. Tables may extract poorly.
- Chunks never cross page boundaries, so a rule spanning two pages is split.
- No follow-up questions: each question is answered on its own.
- Greetings such as "hi" are treated as questions and usually get a "cannot find" reply.
- Citation checks confirm a cited source exists, not that it supports the claim.
- The 0.30 similarity cut-off removes clearly unrelated questions. Related
  questions the documents don't cover can pass it, so the model's refusal is also needed.
- A 3-billion-parameter model can ignore instructions. Answers should be checked against the shown sources.
- One document set is searched at a time (demo or uploaded).
- Not suitable for real banking decisions.

## Privacy

Documents, questions and answers stay on your computer. Only the one-time
model downloads use the internet.