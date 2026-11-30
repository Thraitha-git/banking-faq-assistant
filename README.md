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

## Structure
- `src/` pipeline modules
- `scripts/` command-line tools
- `tests/` automated tests
- `data/sample/` fictional demo PDFs (committed)
- `data/raw/` your own PDFs (not committed)
- `data/index/` generated index (not committed)

## Status
Phase 0 (setup). The app is not functional yet.
