"""Unit tests for app.core.llm_client."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.llm_client import LLMClient, LLMError, extract_json


class TestLLMClient(unittest.TestCase):
    def test_extract_json_plain(self):
        data = extract_json('{"key": "value", "num": 42}')
        self.assertEqual(data, {"key": "value", "num": 42})

    def test_extract_json_markdown_fences(self):
        raw = "Here is the response:\n```json\n{\"status\": \"ok\", \"items\": [1, 2]}\n```\nHope that helps!"
        data = extract_json(raw)
        self.assertEqual(data, {"status": "ok", "items": [1, 2]})

    def test_extract_json_unfenced_with_text(self):
        raw = "Some introductory text... {\"risk\": \"High\", \"mitigation\": \"Test\"} more text."
        data = extract_json(raw)
        self.assertEqual(data, {"risk": "High", "mitigation": "Test"})

    def test_extract_json_empty_or_invalid(self):
        with self.assertRaises(LLMError):
            extract_json("")
        with self.assertRaises(LLMError):
            extract_json("Not a json at all")

    def test_mock_provider_sequence(self):
        client = LLMClient(provider="mock", mock_responses=["response1", "response2"])
        self.assertEqual(client.generate("hello 1"), "response1")
        self.assertEqual(client.generate("hello 2"), "response2")
        with self.assertRaises(LLMError):
            client.generate("hello 3")

    def test_generate_json_with_mock(self):
        client = LLMClient(provider="mock", mock_responses=['{"result": true}'])
        obj = client.generate_json("get result")
        self.assertEqual(obj, {"result": True})

    def test_empty_prompt_raises_error(self):
        client = LLMClient(provider="mock", mock_responses=["ok"])
        with self.assertRaises(LLMError):
            client.generate("   ")

    def test_grok_call_success(self):
        fake_response = SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": "Grok replied successfully"}}]},
        )
        with patch.dict("os.environ", {"GROK_API_KEY": "xai-test-key"}):
            with patch("requests.post", return_value=fake_response) as mock_post:
                client = LLMClient(provider="grok")
                reply = client.generate("Test prompt")
                self.assertEqual(reply, "Grok replied successfully")
                mock_post.assert_called_once()

    def test_gemini_call_success(self):
        fake_response = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "candidates": [{"content": {"parts": [{"text": "Gemini replied successfully"}]}}]
            },
        )
        with patch.dict("os.environ", {"GEMINI_API_KEY": "AQ.test-key"}):
            with patch("requests.post", return_value=fake_response) as mock_post:
                client = LLMClient(provider="gemini")
                reply = client.generate("Test prompt")
                self.assertEqual(reply, "Gemini replied successfully")
                mock_post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
