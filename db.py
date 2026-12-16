"""SQLite database initialization and CRUD helpers for Support Ticket Triage AI."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "tickets.db")

VALID_STATUSES = ("open", "in_progress", "resolved")
VALID_CATEGORIES = ("billing", "bug", "feature_request", "account", "other")
VALID_PRIORITIES = ("low", "medium", "high", "urgent")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> str:
    """Resolve the active SQLite database path from env or default."""
    return os.environ.get("TICKETS_DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with row access by column name."""
    target_path = db_path or get_db_path()
    parent = os.path.dirname(target_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """Create the tickets and ai_runs tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open'
                    CHECK (status IN ('open', 'in_progress', 'resolved')),
                category TEXT
                    CHECK (category IS NULL OR category IN ('billing', 'bug', 'feature_request', 'account', 'other')),
                priority TEXT
                    CHECK (priority IS NULL OR priority IN ('low', 'medium', 'high', 'urgent')),
                summary TEXT,
                needs_human_review INTEGER NOT NULL DEFAULT 0,
                human_overridden INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ai_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id INTEGER REFERENCES tickets(id) ON DELETE SET NULL,
                prompt_version TEXT NOT NULL,
                model TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                user_prompt TEXT NOT NULL,
                raw_response TEXT,
                parsed_output TEXT,
                latency_ms INTEGER NOT NULL,
                attempts INTEGER NOT NULL,
                success INTEGER NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def _row_to_ticket(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "subject": row["subject"],
        "body": row["body"],
        "status": row["status"],
        "category": row["category"],
        "priority": row["priority"],
        "summary": row["summary"],
        "needsHumanReview": bool(row["needs_human_review"]),
        "humanOverridden": bool(row["human_overridden"]),
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_tickets(
    status: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return tickets ordered newest-first, optionally filtered by status."""
    with get_connection(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY id DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM tickets ORDER BY id DESC").fetchall()
        return [_row_to_ticket(row) for row in rows]


def get_ticket(ticket_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single ticket by ID, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return _row_to_ticket(row) if row else None


def create_ticket(
    subject: str,
    body: str,
    status: str = "open",
    category: Optional[str] = None,
    priority: Optional[str] = None,
    summary: Optional[str] = None,
    needs_human_review: bool = False,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert a new ticket and return its serialized representation."""
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                subject, body, status, category, priority, summary,
                needs_human_review, human_overridden, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                subject,
                body,
                status,
                category,
                priority,
                summary,
                int(needs_human_review),
                now,
                now,
            ),
        )
        ticket_id = cursor.lastrowid
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return _row_to_ticket(row)


def update_ticket(
    ticket_id: int,
    updates: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update allowed fields on a ticket and return the updated record."""
    allowed_map = {
        "subject": "subject",
        "body": "body",
        "status": "status",
        "category": "category",
        "priority": "priority",
        "summary": "summary",
        "needsHumanReview": "needs_human_review",
        "humanOverridden": "human_overridden",
    }

    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        if not existing:
            return None

        set_clauses: List[str] = []
        values: List[Any] = []
        for api_key, col_name in allowed_map.items():
            if api_key in updates:
                val = updates[api_key]
                if api_key in ("needsHumanReview", "humanOverridden"):
                    val = int(bool(val))
                set_clauses.append(f"{col_name} = ?")
                values.append(val)

        if not set_clauses:
            return _row_to_ticket(existing)

        set_clauses.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(ticket_id)

        conn.execute(
            f"UPDATE tickets SET {', '.join(set_clauses)} WHERE id = ?",
            values,
        )
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return _row_to_ticket(row)


def delete_ticket(ticket_id: int, db_path: Optional[str] = None) -> bool:
    """Delete a ticket by ID. Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,))
        return cursor.rowcount > 0


def _row_to_ai_run(row: sqlite3.Row) -> Dict[str, Any]:
    parsed_output = None
    if row["parsed_output"]:
        try:
            parsed_output = json.loads(row["parsed_output"])
        except Exception:
            parsed_output = row["parsed_output"]

    return {
        "id": row["id"],
        "ticketId": row["ticket_id"],
        "ticketSubject": row["ticket_subject"],
        "humanOverridden": bool(row["human_overridden"]) if row["human_overridden"] is not None else False,
        "promptVersion": row["prompt_version"],
        "model": row["model"],
        "systemPrompt": row["system_prompt"],
        "userPrompt": row["user_prompt"],
        "rawResponse": row["raw_response"],
        "parsedOutput": parsed_output,
        "latencyMs": row["latency_ms"],
        "attempts": row["attempts"],
        "success": bool(row["success"]),
        "error": row["error"],
        "createdAt": row["created_at"],
    }


def create_ai_run(
    prompt_version: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    latency_ms: int,
    attempts: int,
    success: bool,
    ticket_id: Optional[int] = None,
    raw_response: Optional[str] = None,
    parsed_output: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist an AI triage execution trace in ai_runs."""
    now = utc_now_iso()
    serialized_output = json.dumps(parsed_output) if parsed_output is not None else None
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO ai_runs (
                ticket_id, prompt_version, model, system_prompt, user_prompt,
                raw_response, parsed_output, latency_ms, attempts, success, error, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                prompt_version,
                model,
                system_prompt,
                user_prompt,
                raw_response,
                serialized_output,
                latency_ms,
                attempts,
                int(success),
                error,
                now,
            ),
        )
        run_id = cursor.lastrowid
        row = conn.execute(
            """
            SELECT ar.*, t.subject AS ticket_subject, t.human_overridden AS human_overridden
            FROM ai_runs ar
            LEFT JOIN tickets t ON ar.ticket_id = t.id
            WHERE ar.id = ?
            """,
            (run_id,),
        ).fetchone()
        return _row_to_ai_run(row)


def list_ai_runs(
    ticket_id: Optional[int] = None,
    success: Optional[bool] = None,
    limit: int = 100,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return AI execution traces ordered newest-first, with optional filters."""
    clauses: List[str] = []
    params: List[Any] = []
    if ticket_id is not None:
        clauses.append("ar.ticket_id = ?")
        params.append(ticket_id)
    if success is not None:
        clauses.append("ar.success = ?")
        params.append(int(success))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 500)))

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT ar.*, t.subject AS ticket_subject, t.human_overridden AS human_overridden
            FROM ai_runs ar
            LEFT JOIN tickets t ON ar.ticket_id = t.id
            {where_sql}
            ORDER BY ar.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [_row_to_ai_run(row) for row in rows]
