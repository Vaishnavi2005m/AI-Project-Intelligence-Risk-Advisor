"""Diagnostic script to check LLM provider configuration and connectivity."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core import config
from app.core.llm_client import LLMClient, LLMError


def check_llm() -> None:
    print("=" * 65)
    print("   AI PROJECT INTELLIGENCE - LLM CONNECTIVITY CHECK")
    print("=" * 65)

    provider = config.LLM_PROVIDER
    model = config.LLM_MODEL or config.DEFAULT_MODELS.get(provider, "unknown")

    print(f"Configured Provider : {provider}")
    print(f"Target Model        : {model}")
    print("-" * 65)

    if provider == "gemini":
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key or key.startswith("your_"):
            print("Status: [NOTE] GEMINI_API_KEY is not set or using placeholder.")
            print("        Set a valid Gemini key in .env.")
            return

    elif provider == "grok":
        key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")
        if not key or key.startswith("your_"):
            print("Status: [NOTE] GROK_API_KEY is using a placeholder in .env.")
            print("        To connect to live Grok, set your key from https://console.x.ai/")
            print("        Automated tests and server fallback to mock mode seamlessly.")
            return

    elif provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key or key.startswith("your_"):
            print("Status: [NOTE] ANTHROPIC_API_KEY is not set or using placeholder.")
            print("        Set a valid key from https://console.anthropic.com/")
            return

    elif provider == "ollama":
        print(f"Connecting to Ollama at {config.OLLAMA_URL}...")

    try:
        client = LLMClient()
        print("Sending test greeting prompt: 'Hello, respond with: OK'...")
        reply = client.generate("Hello, respond with: OK")
        print(f"Response Received: {reply.strip()[:100]}")
        print("\nStatus: [SUCCESS] LLM connection verified successfully!")
    except LLMError as err:
        print(f"\nStatus: [ERROR] LLM check failed: {err}")
    except Exception as err:
        print(f"\nStatus: [ERROR] Unexpected error: {err}")


if __name__ == "__main__":
    check_llm()
