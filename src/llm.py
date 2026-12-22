"""Optional .env-configured free-tier or local LLM loader.

Supports:
- Google Gemini free tier (GEMINI_API_KEY)
- Groq free tier (GROQ_API_KEY)
- Local Ollama (http://localhost:11434)
- Deterministic fallback (returns None if no LLM is configured)

Never prints or logs API keys.
"""

from __future__ import annotations

import os
import urllib.request
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(".env"))


def _ollama_is_running(base_url: str) -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


@lru_cache(maxsize=1)
def load_chat_llm():
    """Return `(llm_instance_or_None, provider_label)` based on `.env`."""
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()

    if provider == "deterministic":
        return None, "deterministic_fallback"

    if provider in ("auto", "gemini") and os.getenv("GEMINI_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return (
            ChatGoogleGenerativeAI(
                model=model,
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=0.0,
            ),
            f"gemini:{model}",
        )

    if provider in ("auto", "groq") and os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return (
            ChatGroq(
                model=model,
                groq_api_key=os.getenv("GROQ_API_KEY"),
                temperature=0.0,
            ),
            f"groq:{model}",
        )

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    if provider in ("auto", "ollama") and _ollama_is_running(ollama_url):
        from langchain_ollama import ChatOllama

        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        return (
            ChatOllama(model=model, base_url=ollama_url, temperature=0.0),
            f"ollama:{model}",
        )

    return None, "deterministic_fallback"
