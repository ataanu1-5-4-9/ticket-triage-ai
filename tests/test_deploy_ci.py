"""Tests for Gemini provider switching, IP rate limiting, and CI eval threshold gates."""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from db import create_ticket, init_db
from evals.run_eval import check_thresholds
import server
from server import RateLimiter, TicketRequestHandler
from triage_service import call_gemini_chat, get_default_model, get_llm_provider


class _FakeSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


class _FakeHttpResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ProviderAndCiTests(unittest.TestCase):
    """Tests for multi-provider selection, Gemini REST client, rate limiting, and CI gates."""

    def test_provider_auto_detection(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_llm_provider(), "ollama")
            self.assertEqual(get_default_model(), "llama3.2")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            self.assertEqual(get_llm_provider(), "gemini")
            self.assertEqual(get_default_model(), "gemini-3.5-flash-lite")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "LLM_PROVIDER": "ollama"}, clear=True):
            self.assertEqual(get_llm_provider(), "ollama")

    def test_call_gemini_chat_requires_key_and_parses_response(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                call_gemini_chat("gemini-2.5-flash", "sys", "usr")

        fake_resp = _FakeHttpResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"category":"billing","priority":"high","summary":"Duplicate charge reported.","needsHumanReview":false}'
                                }
                            ]
                        }
                    }
                ]
            }
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "secret-key"}, clear=True):
            with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
                text = call_gemini_chat("gemini-3.5-flash-lite", "SYS", "USR", timeout_s=5.0)

        self.assertIn("Duplicate charge reported.", text)
        req_obj = mock_open.call_args[0][0]
        self.assertEqual(req_obj.headers["X-goog-api-key"], "secret-key")
        self.assertIn("gemini-3.5-flash-lite:generateContent", req_obj.full_url)

    def test_rate_limiter_and_http_429(self) -> None:
        limiter = RateLimiter(max_requests=2, window_s=60.0)
        self.assertEqual(limiter.allow("1.2.3.4", now=100.0)[0], True)
        self.assertEqual(limiter.allow("1.2.3.4", now=110.0)[0], True)
        allowed, retry_after = limiter.allow("1.2.3.4", now=120.0)
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)
        self.assertTrue(limiter.allow("1.2.3.4", now=161.0)[0])

        with tempfile.TemporaryDirectory() as tmp_dir:
            old_db = os.environ.get("TICKETS_DB_PATH")
            old_quiet = os.environ.get("QUIET_HTTP_LOGS")
            old_limiter = server.TRIAGE_RATE_LIMITER
            try:
                os.environ["TICKETS_DB_PATH"] = os.path.join(tmp_dir, "test.db")
                os.environ["QUIET_HTTP_LOGS"] = "1"
                init_db()
                ticket = create_ticket("Test", "Body text here")
                server.TRIAGE_RATE_LIMITER = RateLimiter(max_requests=1, window_s=60.0)

                fake_triage = {
                    "data": {
                        "category": "other",
                        "priority": "low",
                        "summary": "General test ticket summary.",
                        "needsHumanReview": False,
                    },
                    "meta": {
                        "promptVersion": "v3",
                        "model": "llama3.2",
                        "systemPrompt": "S",
                        "userPrompt": "U",
                        "rawResponse": "{}",
                        "parsedOutput": {},
                        "latencyMs": 10,
                        "attempts": 1,
                        "success": True,
                        "error": None,
                    },
                }

                def send_retriage():
                    req = f"POST /api/tickets/{ticket['id']}/triage HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 9.9.9.9\r\n\r\n".encode("utf-8")
                    sock = _FakeSocket(req)
                    TicketRequestHandler(sock, ("127.0.0.1", 0), None)
                    raw_resp = sock._wfile.getvalue().decode("utf-8")
                    head, body = raw_resp.split("\r\n\r\n", 1)
                    code = int(head.splitlines()[0].split(" ")[1])
                    return code, head, json.loads(body)

                with patch("triage_service.triage_ticket", return_value=fake_triage):
                    code1, _, _ = send_retriage()
                    code2, head2, body2 = send_retriage()

                self.assertEqual(code1, 200)
                self.assertEqual(code2, 429)
                self.assertIn("Retry-After:", head2)
                self.assertIn("Rate limit exceeded", body2["error"])
            finally:
                server.TRIAGE_RATE_LIMITER = old_limiter
                if old_db is None:
                    os.environ.pop("TICKETS_DB_PATH", None)
                else:
                    os.environ["TICKETS_DB_PATH"] = old_db
                if old_quiet is None:
                    os.environ.pop("QUIET_HTTP_LOGS", None)
                else:
                    os.environ["QUIET_HTTP_LOGS"] = old_quiet

    def test_ci_eval_thresholds(self) -> None:
        report = {"metrics": {"schemaValidPct": 96.7, "exactMatchPct": 66.7}}
        self.assertEqual(check_thresholds(report, min_schema_valid=95.0, min_exact_match=60.0), [])
        failures = check_thresholds(report, min_schema_valid=98.0, min_exact_match=70.0)
        self.assertEqual(len(failures), 2)
        self.assertIn("schemaValidPct", failures[0])
        self.assertIn("exactMatchPct", failures[1])


if __name__ == "__main__":
    unittest.main()
