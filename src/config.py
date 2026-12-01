"""Central settings. Change values here, not inside other modules."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample"
RAW_DIR = ROOT_DIR / "data" / "raw"
INDEX_DIR = ROOT_DIR / "data" / "index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3.2:3b"

CHUNK_SIZE = 80
CHUNK_OVERLAP = 25

# Page headers/footers that would add noise to every embedding.
DEMO_MARKER = "FICTIONAL - FOR DEMONSTRATION ONLY"
BOILERPLATE_PATTERNS = [
    rf"^{DEMO_MARKER}.*$",
    r"^Page \d+( of \d+)?$",
]


# Retrieval
TOP_K = 3  # chunks returned per question


# Generation
LLM_TEMPERATURE = 0  # least random output
LLM_CONTEXT_TOKENS = 4096


# Refuse without calling the model if even the best chunk scores below this.
MIN_SCORE = 0.30


# Files uploaded through the app (ignored by Git, inside data/raw)
UPLOAD_DIR = RAW_DIR / "uploads"