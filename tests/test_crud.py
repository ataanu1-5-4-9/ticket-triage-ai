"""Integration tests for Step 1 Support Ticket CRUD API and SQLite layer."""

import io
import json
import os
import tempfile
import unittest

from db import init_db
from server import TicketRequestHandler


class _FakeSocket:
    """Minimal socket adapter so BaseHTTPRequestHandler runs in-memory."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


class TicketCrudApiTests(unittest.TestCase):
    """Test full HTTP CRUD lifecycle against an isolated temporary SQLite DB."""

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

    def test_health_and_static_index(self) -> None:
        status, payload = self._request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"status": "ok"})

        status_html, html = self._request("GET", "/")
        self.assertEqual(status_html, 200)
        self.assertIn("Support Ticket Triage AI", html)

    def test_full_crud_lifecycle(self) -> None:
        # Create
        status, created = self._request(
            "POST",
            "/api/tickets",
            {
                "subject": "Charged twice",
                "body": "My card was billed twice for Pro plan.",
                "category": "billing",
                "priority": "high",
            },
        )
        self.assertEqual(status, 201)
        ticket_id = created["ticket"]["id"]
        self.assertEqual(created["ticket"]["status"], "open")
        self.assertFalse(created["ticket"]["humanOverridden"])

        # List + status filter
        status, listed = self._request("GET", "/api/tickets?status=open")
        self.assertEqual(status, 200)
        self.assertEqual(len(listed["tickets"]), 1)

        # Get single
        status, fetched = self._request("GET", f"/api/tickets/{ticket_id}")
        self.assertEqual(status, 200)
        self.assertEqual(fetched["ticket"]["subject"], "Charged twice")

        # Update status and override priority
        status, updated = self._request(
            "PATCH",
            f"/api/tickets/{ticket_id}",
            {"status": "in_progress", "priority": "urgent"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(updated["ticket"]["status"], "in_progress")
        self.assertEqual(updated["ticket"]["priority"], "urgent")
        self.assertTrue(updated["ticket"]["humanOverridden"])

        # Delete
        status, deleted = self._request("DELETE", f"/api/tickets/{ticket_id}")
        self.assertEqual(status, 200)
        self.assertTrue(deleted["deleted"])

        # Confirm 404 after delete
        status, missing = self._request("GET", f"/api/tickets/{ticket_id}")
        self.assertEqual(status, 404)
        self.assertIn("error", missing)

    def test_validation_errors(self) -> None:
        status, err = self._request("POST", "/api/tickets", {"subject": "   ", "body": "Hello"})
        self.assertEqual(status, 400)
        self.assertIn("subject", err["error"])

        status, err = self._request("GET", "/api/tickets?status=invalid")
        self.assertEqual(status, 400)
        self.assertIn("Invalid status", err["error"])


if __name__ == "__main__":
    unittest.main()
