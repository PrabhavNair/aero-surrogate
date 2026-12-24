"""Project settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent

# Folders ingest.py reads by default.
DATA_DIRS = [
    PROJECT_ROOT / "data",
]

CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")
COLLECTION_NAME = "aero_documents"

# Runs locally, no API calls.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Groq is free to use, with generous rate limits on small models.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# Replaces the retired llama-3.1-8b-instant; supports tool calling.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_TOOL_CALLS = 5
MAX_TOKENS = 2048

# Chunking for .txt and .md files
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 150

LOG_DIR = PROJECT_ROOT / "logs"
TRACE_LOG_PATH = LOG_DIR / "agent_trace.jsonl"

# Folder with predict.py, surrogate_model.pt and norm_stats.json.
SURROGATE_DIR = PROJECT_ROOT / "neural-wind-tunnel"
