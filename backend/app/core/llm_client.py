"""One small interface to a Large Language Model.

Every agent calls `LLMClient.generate()` or `LLMClient.generate_json()` and never talks
to a provider directly. To change provider, edit LLM_PROVIDER in the `.env` file.

Providers:
    anthropic : hosted Claude API (needs ANTHROPIC_API_KEY)
    ollama    : local model served by Ollama (no key, free, needs Ollama installed)
    mock      : returns canned responses, used by tests (no network)
"""

import json
import os
import re
from typing import Any, List, Optional

from app.core import config


class LLMError(RuntimeError):
    """Raised for any problem when calling the LLM (missing key, rate limit, timeout, bad JSON)."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _sanitize_error_text(text: str) -> str:
    """Strip potential secret tokens from provider error messages."""
    if not text:
        return ""
    cleaned = re.sub(r"(AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z._-]{20,}|sk-[A-Za-z0-9_-]{16,})", "[REDACTED_KEY]", text)
    return cleaned[:400]


def extract_json(text: str) -> Any:
    """Parse JSON from an LLM reply.

    Models sometimes wrap JSON in ```json fences or add a sentence before or after it.
    This tries the whole text, then a fenced block, then the first {...} or [...] block.

    Raises:
        LLMError: If no valid JSON can be found.
    """
    if text is None or not str(text).strip():
        raise LLMError("The LLM returned an empty reply.")
    raw = str(text).strip()

    candidates = [raw]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())

    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise LLMError(f"Could not find valid JSON in the LLM reply: {raw[:200]!r}")


class LLMClient:
    """Provider-independent LLM client."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        mock_responses: Optional[List[str]] = None,
    ) -> None:
        """
        Args:
            provider: "anthropic", "ollama" or "mock". Defaults to LLM_PROVIDER from config.
            model: Model name. Defaults to LLM_MODEL, then the provider default.
            max_tokens: Maximum tokens in the reply.
            temperature: Optional. If None it is not sent, and the provider default is used.
            mock_responses: Replies returned in order by the "mock" provider.
        """
        self.provider = (provider or config.LLM_PROVIDER).lower()
        if self.provider not in config.DEFAULT_MODELS:
            raise LLMError(
                f"Unknown LLM provider {self.provider!r}. Use one of: {', '.join(config.DEFAULT_MODELS)}."
            )
        self.model = model or config.LLM_MODEL or config.DEFAULT_MODELS[self.provider]
        self.max_tokens = max_tokens or config.LLM_MAX_TOKENS
        self.temperature = temperature
        self.mock_responses: List[str] = list(mock_responses or [])
        self.calls: List[dict] = []  # record of prompts, handy for tests and debugging
        self._anthropic_client = None

    # ------------------------------------------------------------------ public
    def generate(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        """Send a prompt and return the reply text.

        Args:
            prompt: The user prompt.
            system: Optional system instruction.
            json_mode: Ask the provider for JSON output when it supports that (Ollama).
        """
        if not prompt or not prompt.strip():
            raise LLMError("Prompt is empty.")
        self.calls.append({"prompt": prompt, "system": system})

        if self.provider == "gemini":
            return self._call_gemini(prompt, system, json_mode)
        if self.provider == "anthropic":
            return self._call_anthropic(prompt, system)
        if self.provider == "ollama":
            return self._call_ollama(prompt, system, json_mode)
        if self.provider == "grok":
            return self._call_grok(prompt, system, json_mode)
        return self._call_mock()

    def generate_json(self, prompt: str, system: str = "", retries: int = 1) -> Any:
        """Send a prompt and return the reply parsed as JSON.

        If the reply is not valid JSON, it asks again (up to `retries` times) with a
        reminder to return JSON only.
        """
        json_system = (system + "\n\n" if system else "") + (
            "Respond with valid JSON only. Do not add explanations or markdown fences."
        )
        last_error: Optional[LLMError] = None
        current_prompt = prompt
        for _ in range(retries + 1):
            reply = self.generate(current_prompt, system=json_system, json_mode=True)
            try:
                return extract_json(reply)
            except LLMError as err:
                last_error = err
                current_prompt = (
                    prompt + "\n\nYour previous reply was not valid JSON. "
                    "Reply again with the JSON object only."
                )
        raise LLMError(f"LLM did not return valid JSON after {retries + 1} attempts: {last_error}")

    # --------------------------------------------------------------- providers
    def _call_anthropic(self, prompt: str, system: str) -> str:
        try:
            import anthropic
        except ImportError as err:
            raise LLMError("The 'anthropic' package is missing. Run: pip install anthropic") from err

        if self._anthropic_client is None:
            if not os.getenv("ANTHROPIC_API_KEY"):
                raise LLMError(
                    "ANTHROPIC_API_KEY is not set. Add it to the .env file in the project root "
                    "(see .env.example), or switch LLM_PROVIDER to 'ollama'."
                )
            try:
                self._anthropic_client = anthropic.Anthropic(timeout=config.LLM_TIMEOUT_SECONDS)
            except Exception as err:  # missing ANTHROPIC_API_KEY raises here
                raise LLMError(
                    "Could not create the Anthropic client. Set ANTHROPIC_API_KEY in your .env file."
                ) from err

        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        try:
            response = self._anthropic_client.messages.create(**kwargs)
        except anthropic.RateLimitError as err:
            raise LLMError("Anthropic API rate limit exceeded. Please wait and try again.", status_code=429) from err
        except anthropic.AuthenticationError as err:
            raise LLMError("Anthropic API key is invalid or unauthorized. Check ANTHROPIC_API_KEY in .env.", status_code=503) from err
        except anthropic.APITimeoutError as err:
            raise LLMError("Anthropic API request timed out. Please retry.", status_code=504) from err
        except anthropic.APIError as err:
            raise LLMError(f"Anthropic API error: {_sanitize_error_text(str(err))}", status_code=502) from err
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text")

    def _call_ollama(self, prompt: str, system: str, json_mode: bool) -> str:
        import requests

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict = {"model": self.model, "messages": messages, "stream": False}
        if json_mode:
            payload["format"] = "json"
        if self.temperature is not None:
            payload["options"] = {"temperature": self.temperature}

        try:
            response = requests.post(
                f"{config.OLLAMA_URL}/api/chat", json=payload, timeout=config.LLM_TIMEOUT_SECONDS
            )
            response.raise_for_status()
        except requests.exceptions.Timeout as err:
            raise LLMError(f"Ollama request timed out after {config.LLM_TIMEOUT_SECONDS}s.", status_code=504) from err
        except requests.exceptions.ConnectionError as err:
            raise LLMError(
                f"Cannot reach Ollama at {config.OLLAMA_URL}. Is Ollama running? "
                f"(Start it, then run: ollama pull {self.model})",
                status_code=503,
            ) from err
        except requests.exceptions.RequestException as err:
            raise LLMError(f"Ollama request failed: {_sanitize_error_text(str(err))}", status_code=502) from err
        return response.json().get("message", {}).get("content", "")

    def _call_grok(self, prompt: str, system: str, json_mode: bool) -> str:
        import requests

        api_key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")
        if not api_key:
            raise LLMError(
                "GROK_API_KEY (or XAI_API_KEY) is not set in your .env file. "
                "Add your Grok key from x.ai, or switch LLM_PROVIDER to 'ollama' or 'mock'."
            )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                config.GROK_URL,
                headers=headers,
                json=payload,
                timeout=config.LLM_TIMEOUT_SECONDS,
            )
            status = getattr(response, "status_code", 200)
            if status >= 400:
                try:
                    err_json = response.json()
                    err_msg = err_json.get("error") or err_json.get("message") or str(getattr(response, "text", ""))
                except Exception:
                    err_msg = str(getattr(response, "text", status))
                safe_msg = _sanitize_error_text(str(err_msg))
                if status == 429:
                    raise LLMError(f"Grok rate limit exceeded: {safe_msg}", status_code=429)
                if status in (401, 403):
                    raise LLMError("Grok API key is invalid or unauthorized. Check GROK_API_KEY in .env.", status_code=503)
                raise LLMError(f"Grok API error ({status}): {safe_msg}", status_code=502)
        except LLMError:
            raise
        except requests.exceptions.Timeout as err:
            raise LLMError("Grok API request timed out. Please retry.", status_code=504) from err
        except requests.exceptions.RequestException as err:
            raise LLMError(f"Grok API network request failed: {_sanitize_error_text(str(err))}", status_code=503) from err

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise LLMError(f"Grok returned an empty response: {data}")
        return choices[0].get("message", {}).get("content", "")

    def _call_gemini(self, prompt: str, system: str, json_mode: bool) -> str:
        import time
        import requests

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in your .env file. "
                "Add your Gemini API key, or switch LLM_PROVIDER to 'ollama' or 'mock'."
            )

        payload: dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        gen_config: dict = {}
        if self.max_tokens:
            gen_config["maxOutputTokens"] = self.max_tokens
        if self.temperature is not None:
            gen_config["temperature"] = self.temperature
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        if gen_config:
            payload["generationConfig"] = gen_config

        headers = {
            "x-goog-api-key": api_key.strip(),
            "Content-Type": "application/json",
        }
        url = f"{config.GEMINI_URL}/{self.model}:generateContent"

        response = None
        for attempt in range(3):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=config.LLM_TIMEOUT_SECONDS,
                )
                status = getattr(response, "status_code", 200)
                if status in (429, 503) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if status >= 400:
                    try:
                        err_json = response.json()
                        err_obj = err_json.get("error", {})
                        err_msg = (
                            err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                        ) or err_json.get("message") or str(getattr(response, "text", ""))
                    except Exception:
                        err_msg = str(getattr(response, "text", status))
                    safe_msg = _sanitize_error_text(str(err_msg))
                    if status == 429:
                        raise LLMError(
                            f"Gemini quota or rate limit exceeded for model '{self.model}'. Try again later or switch provider in .env. ({safe_msg})",
                            status_code=429,
                        )
                    if status in (401, 403):
                        raise LLMError(
                            "Gemini API authentication failed. Verify GEMINI_API_KEY in .env.",
                            status_code=503,
                        )
                    if status == 404:
                        raise LLMError(
                            f"Configured Gemini model '{self.model}' was not found. Update LLM_MODEL in .env.",
                            status_code=502,
                        )
                    raise LLMError(f"Gemini API error ({status}): {safe_msg}", status_code=502)
                break
            except LLMError:
                raise
            except requests.exceptions.Timeout as err:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMError("Gemini API request timed out. Please retry.", status_code=504) from err
            except requests.exceptions.RequestException as err:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LLMError(f"Gemini API network request failed: {_sanitize_error_text(str(err))}", status_code=503) from err

        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMError(f"Gemini returned an empty response: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        answer_parts = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ]
        if not answer_parts:
            answer_parts = [p.get("text", "") for p in parts if isinstance(p, dict)]
        return "".join(answer_parts)

    def _call_mock(self) -> str:
        if not self.mock_responses:
            raise LLMError("Mock LLM has no more responses queued.")
        return self.mock_responses.pop(0)
