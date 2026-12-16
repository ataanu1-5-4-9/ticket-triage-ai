"""Strict schema definition and validation for AI ticket triage outputs."""

import json
import re
from typing import Any, Dict

from db import VALID_CATEGORIES, VALID_PRIORITIES

EXPECTED_KEYS = {"category", "priority", "summary", "needsHumanReview"}

TRIAGE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(VALID_CATEGORIES)},
        "priority": {"type": "string", "enum": list(VALID_PRIORITIES)},
        "summary": {"type": "string", "minLength": 10, "maxLength": 200},
        "needsHumanReview": {"type": "boolean"},
    },
    "required": ["category", "priority", "summary", "needsHumanReview"],
    "additionalProperties": False,
}

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class TriageValidationError(ValueError):
    """Raised when raw LLM output cannot be parsed or fails schema checks."""


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def validate_triage_output(raw_text: str) -> Dict[str, Any]:
    """Parse raw model text as JSON and enforce strict triage schema rules."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise TriageValidationError("Model returned an empty response.")

    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise TriageValidationError(f"Output is not valid JSON: {exc.msg}") from exc

    if not isinstance(data, dict):
        raise TriageValidationError("JSON root must be an object.")

    missing = EXPECTED_KEYS - set(data.keys())
    if missing:
        raise TriageValidationError(f"Missing required keys: {', '.join(sorted(missing))}.")

    extra = set(data.keys()) - EXPECTED_KEYS
    if extra:
        raise TriageValidationError(f"Unexpected extra keys: {', '.join(sorted(extra))}.")

    category = data["category"]
    if not isinstance(category, str) or category not in VALID_CATEGORIES:
        raise TriageValidationError(
            f"Invalid category {category!r}. Must be one of: {', '.join(VALID_CATEGORIES)}."
        )

    priority = data["priority"]
    if not isinstance(priority, str) or priority not in VALID_PRIORITIES:
        raise TriageValidationError(
            f"Invalid priority {priority!r}. Must be one of: {', '.join(VALID_PRIORITIES)}."
        )

    summary = data["summary"]
    if not isinstance(summary, str):
        raise TriageValidationError("summary must be a string.")
    summary_trimmed = summary.strip()
    if len(summary_trimmed) < 10 or len(summary_trimmed) > 200:
        raise TriageValidationError(
            f"summary length must be between 10 and 200 characters (got {len(summary_trimmed)})."
        )

    needs_review = data["needsHumanReview"]
    if not isinstance(needs_review, bool):
        raise TriageValidationError("needsHumanReview must be a boolean (true or false).")

    return {
        "category": category,
        "priority": priority,
        "summary": summary_trimmed,
        "needsHumanReview": needs_review,
    }
