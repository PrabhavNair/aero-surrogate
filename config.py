"""Central configuration for the aero-agent RAG pipeline and chat agent."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Ingestion sources -------------------------------------------------
# Folders that ingest.py reads by default. Point this at additional
# folders later (e.g. other projects' output dirs) either by editing
# this list or passing extra paths on the ingest.py command line.
DATA_DIRS = [
    PROJECT_ROOT / "data",
]

# --- Vector store --------------------------------------------------------
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "aero_documents"

# Local, offline embedding model (sentence-transformers). No API calls.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Agent -----------------------------------------------------------------
# Groq's API is OpenAI-compatible and free to use, with generous rate
# limits on small models like llama-3.1-8b-instant.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# llama-3.1-8b-instant has been retired from Groq's lineup; gpt-oss-20b is
# its closest current replacement (small, fast, generous free-tier limits,
# supports tool calling).
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_TOOL_CALLS = 5
MAX_TOKENS = 2048

# --- Text chunking (plain text / markdown loader) ---------------------
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 150

# --- Logging -------------------------------------------------------------
LOG_DIR = PROJECT_ROOT / "logs"
TRACE_LOG_PATH = LOG_DIR / "agent_trace.jsonl"

# --- Neural wind tunnel (surrogate model) ------------------------------
# Folder holding the trained surrogate (predict.py, surrogate_model.pt,
# norm_stats.json). If you move that project somewhere else, update this.
SURROGATE_DIR = PROJECT_ROOT / "neural-wind-tunnel"

