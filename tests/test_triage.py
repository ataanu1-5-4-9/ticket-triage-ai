"""Unit and integration tests for Step 2 AI triage schema, retries, fallback, and API wiring."""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from db import init_db
from server import TicketRequestHandler
from triage_schema import TriageValidationError, validate_triage_output
from triage_service import triage_ticket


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


class TriageSchemaTests(unittest.TestCase):
    """Tests for strict JSON parsing and schema validation."""

    def test_valid_json_and_fence_stripping(self) -> None:
        raw = """```json
        {
          "category": "billing",
          "priority": "high",
          "summary": "Customer was charged twice for monthly subscription.",
          "needsHumanReview": false
        }
        ```"""
        parsed = validate_triage_output(raw)
        self.assertEqual(parsed["category"], "billing")
        self.assertEqual(parsed["priority"], "high")
        self.assertFalse(parsed["needsHumanReview"])

    def test_rejects_bad_enum_and_extra_keys(self) -> None:
        bad_enum = json.dumps(
            {
                "category": "refunds",
                "priority": "high",
                "summary": "Valid length summary here.",
                "needsHumanReview": False,
            }
        )
        with self.assertRaises(TriageValidationError) as ctx:
            validate_triage_output(bad_enum)
        self.assertIn("Invalid category", str(ctx.exception))

        extra_key = json.dumps(
            {
                "category": "bug",
                "priority": "low",
                "summary": "Valid length summary here.",
                "needsHumanReview": False,
                "confidence": 0.9,
            }
        )
        with self.assertRaises(TriageValidationError) as ctx2:
            validate_triage_output(extra_key)
        self.assertIn("Unexpected extra keys", str(ctx2.exception))

    def test_rejects_short_summary_and_non_bool_flag(self) -> None:
        short_summary = json.dumps(
            {
                "category": "bug",
                "priority": "low",
                "summary": "Too short",
                "needsHumanReview": False,
            }
        )
        with self.assertRaises(TriageValidationError):
            validate_triage_output(short_summary)

        bad_bool = json.dumps(
            {
                "category": "bug",
                "priority": "low",
                "summary": "Valid length summary here.",
                "needsHumanReview": "false",
            }
        )
        with self.assertRaises(TriageValidationError):
            validate_triage_output(bad_bool)


class TriageServiceRetryTests(unittest.TestCase):
    """Tests for self-correcting retries and safe fallback behavior."""

    def test_retries_with_validation_error_and_succeeds(self) -> None:
        seen_prompts = []

        def fake_caller(model: str, system_prompt: str, user_prompt: str, timeout_s: float) -> str:
            seen_prompts.append(user_prompt)
            if len(seen_prompts) == 1:
                return '{"category":"unknown","priority":"urgent","summary":"Broken login page","needsHumanReview":false}'
            return '{"category":"account","priority":"urgent","summary":"User cannot log into account due to 2FA error.","needsHumanReview":false}'

        result = triage_ticket(
            subject="Locked out",
            body="2FA code is rejected every time.",
            llm_caller=fake_caller,
        )
        self.assertTrue(result["meta"]["success"])
        self.assertEqual(result["meta"]["attempts"], 2)
        self.assertEqual(result["data"]["category"], "account")
        self.assertIn("Your previous output failed validation", seen_prompts[1])
        self.assertIn("Invalid category", seen_prompts[1])

    def test_fallback_when_all_attempts_fail(self) -> None:
        def failing_caller(model: str, system_prompt: str, user_prompt: str, timeout_s: float) -> str:
            raise TimeoutError("Timed out")

        result = triage_ticket(
            subject="Payment page frozen",
            body="Checkout button spins forever.",
            max_attempts=3,
            llm_caller=failing_caller,
        )
        self.assertFalse(result["meta"]["success"])
        self.assertEqual(result["meta"]["attempts"], 3)
        self.assertEqual(result["data"]["category"], "other")
        self.assertEqual(result["data"]["priority"], "medium")
        self.assertTrue(result["data"]["needsHumanReview"])
        self.assertIn("Timed out", result["meta"]["error"])


class TriageEndpointTests(unittest.TestCase):
    """End-to-end tests for auto-triage on create and re-triage endpoint."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._old_db_path = os.environ.get("TICKETS_DB_PATH")
        self._old_quiet = os.environ.get("QUIET_HTTP_LOGS")
        os.environ["TICKETS_DB_PATH"] = os.path.join(self._tmp_dir.name, "test.db")
        os.environ["QUIET_HTTP_LOGS"] = "1"
        init_db()

    def tearDown(self) -> None:
        if self._old_db_path is None:
            os.environ.pop("TICKETS_DB_PATH", None)
        else:
            os.environ["TICKETS_DB_PATH"] = self._old_db_path
        if self._old_quiet is None:
            os.environ.pop("QUIET_HTTP_LOGS", None)
        else:
            os.environ["QUIET_HTTP_LOGS"] = self._old_quiet
        self._tmp_dir.cleanup()

    def _request(self, method: str, path: str, body: dict = None):
        payload = json.dumps(body).encode("utf-8") if body is not None else b""
        headers = [f"{method} {path} HTTP/1.1", "Host: localhost"]
        if body is not None:
            headers.append("Content-Type: application/json")
            headers.append(f"Content-Length: {len(payload)}")
        raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + payload
        sock = _FakeSocket(raw_req)
        TicketRequestHandler(sock, ("127.0.0.1", 0), None)
        raw_resp = sock._wfile.getvalue().decode("utf-8")
        head, resp_body = raw_resp.split("\r\n\r\n", 1)
        status_code = int(head.splitlines()[0].split(" ")[1])
        return status_code, json.loads(resp_body)

    def test_create_auto_triages_and_retriage_resets_override(self) -> None:
        first_result = {
            "data": {
                "category": "bug",
                "priority": "high",
                "summary": "App crashes immediately on export click.",
                "needsHumanReview": False,
            },
            "meta": {
                "promptVersion": "v1",
                "model": "llama3.2",
                "latencyMs": 42,
                "attempts": 1,
                "success": True,
                "error": None,
            },
        }
        with patch("triage_service.triage_ticket", return_value=first_result):
            status, created = self._request(
                "POST",
                "/api/tickets",
                {"subject": "Crash on export", "body": "Clicking export crashes the tab."},
            )
        self.assertEqual(status, 201)
        ticket_id = created["ticket"]["id"]
        self.assertEqual(created["ticket"]["category"], "bug")
        self.assertEqual(created["ticket"]["priority"], "high")
        self.assertEqual(created["ticket"]["summary"], "App crashes immediately on export click.")
        self.assertTrue(created["triage"]["success"])

        # Human edits priority -> sets humanOverridden = True
        status, patched = self._request("PATCH", f"/api/tickets/{ticket_id}", {"priority": "urgent"})
        self.assertEqual(status, 200)
        self.assertTrue(patched["ticket"]["humanOverridden"])

        # Re-triage resets humanOverridden = False
        second_result = {
            "data": {
                "category": "bug",
                "priority": "urgent",
                "summary": "Critical crash when exporting CSV reports.",
                "needsHumanReview": True,
            },
            "meta": {
                "promptVersion": "v1",
                "model": "llama3.2",
                "latencyMs": 35,
                "attempts": 1,
                "success": True,
                "error": None,
            },
        }
        with patch("triage_service.triage_ticket", return_value=second_result):
            status, retriaged = self._request("POST", f"/api/tickets/{ticket_id}/triage")
        self.assertEqual(status, 200)
        self.assertFalse(retriaged["ticket"]["humanOverridden"])
        self.assertTrue(retriaged["ticket"]["needsHumanReview"])
        self.assertEqual(retriaged["ticket"]["summary"], "Critical crash when exporting CSV reports.")


if __name__ == "__main__":
    unittest.main()
