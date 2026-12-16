"""Integration tests for Step 3 AI run logging, /api/ai-runs filters, and /logs UI."""

import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from db import init_db
from server import TicketRequestHandler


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


class AiRunLoggingTests(unittest.TestCase):
    """Test persistence, querying, filtering, and /logs serving for ai_runs."""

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
        parsed_body = json.loads(resp_body) if resp_body.lstrip().startswith("{") else resp_body
        return status_code, parsed_body

    def test_logs_page_served(self) -> None:
        status, html = self._request("GET", "/logs")
        self.assertEqual(status, 200)
        self.assertIn("AI Run Logs", html)

    def test_records_success_and_failure_runs_with_filters(self) -> None:
        success_trace = {
            "data": {
                "category": "billing",
                "priority": "high",
                "summary": "Duplicate invoice reported by customer.",
                "needsHumanReview": False,
            },
            "meta": {
                "promptVersion": "v1",
                "model": "llama3.2",
                "systemPrompt": "SYS PROMPT",
                "userPrompt": "USER PROMPT",
                "rawResponse": '{"category":"billing"}',
                "parsedOutput": {"category": "billing", "priority": "high"},
                "latencyMs": 120,
                "attempts": 1,
                "success": True,
                "error": None,
            },
        }
        with patch("triage_service.triage_ticket", return_value=success_trace):
            status, created1 = self._request(
                "POST",
                "/api/tickets",
                {"subject": "Double bill", "body": "Charged twice today."},
            )
        self.assertEqual(status, 201)
        t1_id = created1["ticket"]["id"]
        self.assertIn("aiRunId", created1["triage"])

        # Simulate human override on ticket 1
        self._request("PATCH", f"/api/tickets/{t1_id}", {"priority": "urgent"})

        # Simulate fallback failure on ticket 2
        fallback_trace = {
            "data": {
                "category": "other",
                "priority": "medium",
                "summary": "Connection timed out fallback.",
                "needsHumanReview": True,
            },
            "meta": {
                "promptVersion": "v1",
                "model": "llama3.2",
                "systemPrompt": "SYS PROMPT",
                "userPrompt": "USER PROMPT RETRY",
                "rawResponse": None,
                "parsedOutput": None,
                "latencyMs": 8000,
                "attempts": 3,
                "success": False,
                "error": "Ollama unreachable",
            },
        }
        with patch("triage_service.triage_ticket", return_value=fallback_trace):
            status, created2 = self._request(
                "POST",
                "/api/tickets",
                {"subject": "Timeout test", "body": "Cannot open dashboard."},
            )
        self.assertEqual(status, 201)
        t2_id = created2["ticket"]["id"]

        # Re-triage ticket 2 -> creates a 3rd run
        with patch("triage_service.triage_ticket", return_value=success_trace):
            status, _ = self._request("POST", f"/api/tickets/{t2_id}/triage")
        self.assertEqual(status, 200)

        # All runs
        status, all_runs = self._request("GET", "/api/ai-runs")
        self.assertEqual(status, 200)
        self.assertEqual(len(all_runs["runs"]), 3)

        # Filter by success=false
        status, failed_runs = self._request("GET", "/api/ai-runs?success=false")
        self.assertEqual(status, 200)
        self.assertEqual(len(failed_runs["runs"]), 1)
        self.assertEqual(failed_runs["runs"][0]["error"], "Ollama unreachable")

        # Filter by ticketId=t1_id and verify humanOverridden surfaced
        status, t1_runs = self._request("GET", f"/api/ai-runs?ticketId={t1_id}")
        self.assertEqual(status, 200)
        self.assertEqual(len(t1_runs["runs"]), 1)
        self.assertTrue(t1_runs["runs"][0]["humanOverridden"])
        self.assertEqual(t1_runs["runs"][0]["systemPrompt"], "SYS PROMPT")

        # Deleting ticket 1 preserves its AiRun trace with ticketId = None
        self._request("DELETE", f"/api/tickets/{t1_id}")
        status, after_del = self._request("GET", "/api/ai-runs")
        self.assertEqual(status, 200)
        self.assertEqual(len(after_del["runs"]), 3)
        orphaned = [r for r in after_del["runs"] if r["id"] == created1["triage"]["aiRunId"]][0]
        self.assertIsNone(orphaned["ticketId"])

        # Bad query parameter returns 400
        status, err = self._request("GET", "/api/ai-runs?success=maybe")
        self.assertEqual(status, 400)
        self.assertIn("success", err["error"])


if __name__ == "__main__":
    unittest.main()
