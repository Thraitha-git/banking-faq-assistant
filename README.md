# Banking FAQ & Policy Assistant (RAG)

A local retrieval-augmented generation assistant over banking policy PDFs.

> The PDFs in `data/sample/` describe an invented "Example Demo Bank". They are
> not real banking policy.

## Architecture

    Ingest: PDF -> page text -> chunks -> embeddings -> FAISS index + metadata
    Query:  question -> embedding -> top-k search -> grounded prompt -> Ollama -> answer + citations

## Stack
Python 3.14, pypdf, Sentence-Transformers (all-MiniLM-L6-v2), FAISS, Ollama, Streamlit.

## Setup (Windows, PowerShell)

    py -3.14 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ollama pull llama3.2:3b

## Verify

    python -m scripts.verify_setup
    pytest -q

## Ingest documents

    python -m scripts.ingest                      # demo PDFs
    python -m scripts.ingest --input data/raw     # your own PDFs

Options: `--chunk-size`, `--overlap` (both in words), `--show`.
Output: `data/index/<folder>/chunks.json` and `index.faiss`.

## Search

    python -m scripts.search "I lost my debit card"
    python -m scripts.search "KYC update" --top-k 5

Limitations: no OCR for scanned PDFs, tables may extract poorly, and chunks do
not cross page boundaries.

## Structure
- `src/` pipeline modules
- `scripts/` command-line tools
- `tests/` automated tests
- `data/sample/` fictional demo PDFs (committed)
- `data/raw/` your own PDFs (not committed)
- `data/index/` generated index (not committed)

## Status
Ingestion, embeddings and FAISS retrieval work. Answer generation with Ollama is next.
