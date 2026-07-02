"""Central configuration. All tunables live here so nothing is hard-coded in logic."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CATALOG_PATH = Path(os.getenv("CATALOG_PATH", DATA_DIR / "catalog.json"))

# Models
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# llama-3.3-70b-versatile was deprecated on Groq's free/dev tier (June 2026).
# Recommended replacement: openai/gpt-oss-120b (tool-calling capable).
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Retrieval
K_DENSE = int(os.getenv("K_DENSE", "30"))   # dense candidates pulled from FAISS
K_OUT = int(os.getenv("K_OUT", "15"))       # candidates handed to the generator
MAX_RECS = 10                               # hard cap from the schema

# Runtime
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "12"))   # seconds per LLM call
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "1"))
