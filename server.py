"""HTTP server and REST API for Support Ticket Triage AI."""

from collections import defaultdict, deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import re
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from db import (
    VALID_CATEGORIES,
    VALID_PRIORITIES,
    VALID_STATUSES,
    create_ai_run,
    create_ticket,
    delete_ticket,
    get_ticket,
    init_db,
    list_ai_runs,
    list_tickets,
    update_ticket,
)
import triage_service

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
TICKET_ID_RE = re.compile(r"^/api/tickets/(\d+)$")
TICKET_TRIAGE_RE = re.compile(r"^/api/tickets/(\d+)/triage$")


class ValidationError(ValueError):
    """Raised when incoming request payload fails validation."""


class RateLimiter:
    """Thread-safe sliding-window IP rate limiter for AI triage routes."""

    def __init__(self, max_requests: int = 30, window_s: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: Optional[float] = None) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for a client key."""
        if self.max_requests <= 0:
            return True, 0
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_s
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_s - (current - bucket[0])) + 1)
                return False, retry_after
            bucket.append(current)
            return True, 0


TRIAGE_RATE_LIMITER = RateLimiter(
    max_requests=int(os.environ.get("RATE_LIMIT_MAX", "30")),
    window_s=float(os.environ.get("RATE_LIMIT_WINDOW_S", "60")),
)


def validate_enum(value: Any, allowed: Tuple[str, ...], field: str, allow_none: bool = False) -> Optional[str]:
    """Validate that a field matches an allowed enum value."""
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or value not in allowed:
        raise ValidationError(f"Invalid {field}. Must be one of: {', '.join(allowed)}.")
    return value


def validate_non_empty_str(value: Any, field: str, max_len: int = 5000) -> str:
    """Validate that a field is a non-empty trimmed string within max_len."""
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string.")
    trimmed = value.strip()
    if not trimmed:
        raise ValidationError(f"{field} cannot be empty.")
    if len(trimmed) > max_len:
        raise ValidationError(f"{field} must be at most {max_len} characters.")
    return trimmed


class TicketRequestHandler(BaseHTTPRequestHandler):
    """Handles static frontend assets and /api/tickets CRUD endpoints."""

    server_version = "TicketTriageAI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("QUIET_HTTP_LOGS") == "1":
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: str) -> None:
        if not os.path.isfile(file_path):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        mime_type, _ = mimetypes.guess_type(file_path)
        with open(file_path, "rb") as f:
            content = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            raise ValidationError("Request body is required.")
        try:
            content_length = int(raw_len)
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header.") from exc
        if content_length <= 0 or content_length > 1_000_000:
            raise ValidationError("Request body size is invalid.")
        raw_body = self.rfile.read(content_length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Request body must be valid JSON.") from exc
        if not isinstance(data, dict):
            raise ValidationError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/api/tickets":
            qs = parse_qs(parsed.query)
            status_filter = qs.get("status", [None])[0]
            try:
                if status_filter is not None:
                    validate_enum(status_filter, VALID_STATUSES, "status")
                tickets = list_tickets(status=status_filter)
                self._send_json(HTTPStatus.OK, {"tickets": tickets})
            except ValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/ai-runs":
            qs = parse_qs(parsed.query)
            ticket_id_raw = qs.get("ticketId", [None])[0]
            success_raw = qs.get("success", [None])[0]
            try:
                ticket_id_filter: Optional[int] = None
                if ticket_id_raw is not None:
                    try:
                        ticket_id_filter = int(ticket_id_raw)
                    except ValueError as exc:
                        raise ValidationError("ticketId must be an integer.") from exc

                success_filter: Optional[bool] = None
                if success_raw is not None:
                    if success_raw not in ("true", "false"):
                        raise ValidationError("success must be 'true' or 'false'.")
                    success_filter = success_raw == "true"

                runs = list_ai_runs(ticket_id=ticket_id_filter, success=success_filter)
                self._send_json(HTTPStatus.OK, {"runs": runs})
            except ValidationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        match = TICKET_ID_RE.match(path)
        if match:
            ticket = get_ticket(int(match.group(1)))
            if not ticket:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ticket not found."})
                return
            self._send_json(HTTPStatus.OK, {"ticket": ticket})
            return

        # Serve static frontend files
        static_routes = {"/": "index.html", "/logs": "logs.html"}
        rel_path = static_routes.get(path, path.lstrip("/"))
        safe_path = os.path.realpath(os.path.join(STATIC_DIR, rel_path))
        if not safe_path.startswith(os.path.realpath(STATIC_DIR) + os.sep):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        self._send_file(safe_path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path

        triage_match = TICKET_TRIAGE_RE.match(path)
        if triage_match:
            self._handle_retriage(int(triage_match.group(1)))
            return

        if path != "/api/tickets":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            data = self._read_json_body()
            subject = validate_non_empty_str(data.get("subject"), "subject", max_len=200)
            body = validate_non_empty_str(data.get("body"), "body", max_len=5000)
            status = validate_enum(data.get("status", "open"), VALID_STATUSES, "status")
            category = validate_enum(data.get("category"), VALID_CATEGORIES, "category", allow_none=True)
            priority = validate_enum(data.get("priority"), VALID_PRIORITIES, "priority", allow_none=True)
            summary = data.get("summary")
            if summary is not None:
                summary = validate_non_empty_str(summary, "summary", max_len=300)

            explicit_triage = category is not None and priority is not None
            auto_triage = data.get("autoTriage", not explicit_triage)
            if not isinstance(auto_triage, bool):
                raise ValidationError("autoTriage must be a boolean.")

            needs_human_review = False
            triage_result: Optional[Dict[str, Any]] = None
            if auto_triage:
                if not self._check_rate_limit():
                    return
                triage_result = triage_service.triage_ticket(subject=subject, body=body)
                triage_data = triage_result["data"]
                if category is None:
                    category = triage_data["category"]
                if priority is None:
                    priority = triage_data["priority"]
                if summary is None:
                    summary = triage_data["summary"]
                needs_human_review = triage_data["needsHumanReview"]

            ticket = create_ticket(
                subject=subject,
                body=body,
                status=status or "open",
                category=category,
                priority=priority,
                summary=summary,
                needs_human_review=needs_human_review,
            )
            response_payload: Dict[str, Any] = {"ticket": ticket}
            if triage_result is not None:
                response_payload["triage"] = self._record_ai_run(ticket["id"], triage_result["meta"])
            self._send_json(HTTPStatus.CREATED, response_payload)
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _record_ai_run(self, ticket_id: int, meta: Dict[str, Any]) -> Dict[str, Any]:
        """Persist full AI run metadata to SQLite and return a compact API summary."""
        saved_run = create_ai_run(
            ticket_id=ticket_id,
            prompt_version=meta["promptVersion"],
            model=meta["model"],
            system_prompt=meta.get("systemPrompt", ""),
            user_prompt=meta.get("userPrompt", ""),
            raw_response=meta.get("rawResponse"),
            parsed_output=meta.get("parsedOutput"),
            latency_ms=meta["latencyMs"],
            attempts=meta["attempts"],
            success=meta["success"],
            error=meta.get("error"),
        )
        return {
            "aiRunId": saved_run["id"],
            "promptVersion": meta["promptVersion"],
            "model": meta["model"],
            "latencyMs": meta["latencyMs"],
            "attempts": meta["attempts"],
            "success": meta["success"],
            "error": meta.get("error"),
        }

    def _client_ip(self) -> str:
        forwarded = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded:
            return forwarded
        return self.client_address[0] if self.client_address else "unknown"

    def _check_rate_limit(self) -> bool:
        allowed, retry_after = TRIAGE_RATE_LIMITER.allow(self._client_ip())
        if allowed:
            return True
        body = json.dumps({"error": "Rate limit exceeded. Try again shortly."}).encode("utf-8")
        self.send_response(HTTPStatus.TOO_MANY_REQUESTS)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Retry-After", str(retry_after))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def _handle_retriage(self, ticket_id: int) -> None:
        existing = get_ticket(ticket_id)
        if not existing:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ticket not found."})
            return

        if not self._check_rate_limit():
            return

        triage_result = triage_service.triage_ticket(
            subject=existing["subject"],
            body=existing["body"],
        )
        triage_data = triage_result["data"]
        updated = update_ticket(
            ticket_id,
            {
                "category": triage_data["category"],
                "priority": triage_data["priority"],
                "summary": triage_data["summary"],
                "needsHumanReview": triage_data["needsHumanReview"],
                "humanOverridden": False,
            },
        )
        triage_summary = self._record_ai_run(ticket_id, triage_result["meta"])
        self._send_json(
            HTTPStatus.OK,
            {
                "ticket": updated,
                "triage": triage_summary,
            },
        )

    def do_PATCH(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        match = TICKET_ID_RE.match(path)
        if not match:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        ticket_id = int(match.group(1))
        existing = get_ticket(ticket_id)
        if not existing:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ticket not found."})
            return

        try:
            data = self._read_json_body()
            updates: Dict[str, Any] = {}

            if "subject" in data:
                updates["subject"] = validate_non_empty_str(data["subject"], "subject", max_len=200)
            if "body" in data:
                updates["body"] = validate_non_empty_str(data["body"], "body", max_len=5000)
            if "status" in data:
                updates["status"] = validate_enum(data["status"], VALID_STATUSES, "status")
            if "category" in data:
                updates["category"] = validate_enum(data["category"], VALID_CATEGORIES, "category", allow_none=True)
            if "priority" in data:
                updates["priority"] = validate_enum(data["priority"], VALID_PRIORITIES, "priority", allow_none=True)
            if "summary" in data:
                updates["summary"] = (
                    None
                    if data["summary"] is None
                    else validate_non_empty_str(data["summary"], "summary", max_len=300)
                )
            if "needsHumanReview" in data:
                if not isinstance(data["needsHumanReview"], bool):
                    raise ValidationError("needsHumanReview must be a boolean.")
                updates["needsHumanReview"] = data["needsHumanReview"]

            # Track manual triage overrides when category or priority is changed
            category_changed = "category" in updates and updates["category"] != existing["category"]
            priority_changed = "priority" in updates and updates["priority"] != existing["priority"]
            if (category_changed or priority_changed) and (
                existing["category"] is not None or existing["priority"] is not None
            ):
                updates["humanOverridden"] = True

            updated = update_ticket(ticket_id, updates)
            self._send_json(HTTPStatus.OK, {"ticket": updated})
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        match = TICKET_ID_RE.match(path)
        if not match:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        ticket_id = int(match.group(1))
        if not delete_ticket(ticket_id):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Ticket not found."})
            return
        self._send_json(HTTPStatus.OK, {"deleted": True, "id": ticket_id})


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Initialize SQLite and create a configured HTTP server instance."""
    init_db()
    return ThreadingHTTPServer((host, port), TicketRequestHandler)


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host, port)
    print(f"Support Ticket Triage AI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()
