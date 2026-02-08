"""Configuration for the Federation 2 bot."""

import os
from pathlib import Path

# Game server
FED2_HOST = os.environ.get("FED2_HOST", "play.federation2.com")
FED2_PORT = int(os.environ.get("FED2_PORT", "30003"))

# Ollama
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b-instruct-q4_K_M")

# Bot behaviour
# Seconds to wait after receiving data before prompting the LLM
# (lets the server finish sending multi-line output)
READ_SETTLE_DELAY = float(os.environ.get("READ_SETTLE_DELAY", "2.0"))

# Maximum number of recent output lines kept in context for the LLM
CONTEXT_LINES = int(os.environ.get("CONTEXT_LINES", "80"))

# Credentials (set via env vars to log in automatically)
FED2_USERNAME = os.environ.get("FED2_USERNAME", "")
FED2_PASSWORD = os.environ.get("FED2_PASSWORD", "")

# Location map persistence (Fed2; second game will get its own DB)
MAP_DB_PATH = os.environ.get(
    "MAP_DB_PATH", str(Path(__file__).resolve().parent / "fed2map.db")
)
