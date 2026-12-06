"""Central configuration: paths, RAG settings and LLM settings.

Values for the LLM come from environment variables (or a `.env` file in the project
root), so API keys are never written in the code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

# ---- Paths -------------------------------------------------------------------
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
SAMPLE_DOCS = PROJECT_ROOT / "data" / "sample_documents"

# ---- RAG settings (Milestone 1) ----------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
COLLECTION_NAME = "project_intelligence"
DEFAULT_PROJECT_ID = "default"

# ---- LLM settings (Milestone 2) ----------------------------------------------
# LLM_PROVIDER: "gemini" | "anthropic" | "ollama" | "grok" | "mock" (tests)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()          # empty = provider default
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2000"))
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
GROK_URL = os.getenv("GROK_URL", "https://api.x.ai/v1/chat/completions")
GEMINI_URL = os.getenv(
    "GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/models"
).rstrip("/")

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "anthropic": "claude-sonnet-5-5",
    "ollama": "llama3.1:8b",
    "grok": "grok-2-latest",
    "mock": "mock",
}
