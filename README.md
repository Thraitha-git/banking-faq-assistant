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

## Ask

    python -m scripts.ask "What is the personal loan processing fee?"
    python -m scripts.check_scores

Requires the Ollama app. Answers without valid citations are not shown. Citation
checks confirm a source number exists, not that the source supports the claim.

## Chat app

    streamlit run app.py --server.address localhost

Choose the demo policies, or upload your own PDFs and index them.

## Structure
- `src/` pipeline modules
- `scripts/` command-line tools
- `tests/` automated tests
- `data/sample/` fictional demo PDFs (committed)
- `data/raw/` your own PDFs (not committed)
- `data/index/` generated index (not committed)

## Status
The Streamlit chat app works with demo and uploaded PDFs.