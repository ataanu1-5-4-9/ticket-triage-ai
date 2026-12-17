"""AI auto-triage service supporting local Ollama and hosted Gemini API with retries and fallback."""

import json
import os
import time
from typing import Any, Callable, Dict, Optional
import urllib.error
import urllib.request

from prompts import build_user_prompt, get_system_prompt
from triage_schema import TRIAGE_JSON_SCHEMA, TriageValidationError, validate_triage_output

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

LlmCaller = Callable[[str, str, str, float], str]


def get_llm_provider() -> str:
    """Resolve active LLM provider ('ollama' or 'gemini')."""
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in ("ollama", "gemini"):
        return explicit
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    return "ollama"


def get_ollama_url() -> str:
    """Return configured Ollama base URL."""
    return os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def get_ollama_model() -> str:
    """Return configured Ollama model name."""
    return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def get_default_model(provider: Optional[str] = None) -> str:
    """Return default model name for the active provider."""
    active_provider = provider or get_llm_provider()
    if active_provider == "gemini":
        return os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return get_ollama_model()


def call_ollama_chat(
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 8.0,
) -> str:
    """Call Ollama /api/chat with JSON schema format enforcement and timeout."""
    url = f"{get_ollama_url()}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "format": TRIAGE_JSON_SCHEMA,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama unreachable at {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Ollama request timed out after {timeout_s}s") from exc

    try:
        parsed = json.loads(raw_body)
        return parsed["message"]["content"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Ollama response shape: {raw_body[:200]}") from exc


def _gemini_response_schema() -> Dict[str, Any]:
    """Return a Gemini-compatible subset of TRIAGE_JSON_SCHEMA."""
    return {
        "type": "OBJECT",
        "properties": {
            "category": {"type": "STRING", "enum": TRIAGE_JSON_SCHEMA["properties"]["category"]["enum"]},
            "priority": {"type": "STRING", "enum": TRIAGE_JSON_SCHEMA["properties"]["priority"]["enum"]},
            "summary": {"type": "STRING"},
            "needsHumanReview": {"type": "BOOLEAN"},
        },
        "required": ["category", "priority", "summary", "needsHumanReview"],
    }


def call_gemini_chat(
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_s: float = 8.0,
) -> str:
    """Call Google Gemini generateContent REST API with structured JSON output."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": _gemini_response_schema(),
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Gemini API unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Gemini request timed out after {timeout_s}s") from exc

    try:
        parsed = json.loads(raw_body)
        return parsed["candidates"][0]["content"]["parts"][0]["text"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected Gemini response shape: {raw_body[:200]}") from exc


def _resolve_caller(provider: str) -> LlmCaller:
    if provider == "gemini":
        return call_gemini_chat
    return call_ollama_chat


def _build_fallback_output(subject: str) -> Dict[str, Any]:
    clean_subject = subject.strip()
    summary = clean_subject[:200] if len(clean_subject) >= 10 else f"Ticket: {clean_subject}"[:200]
    if len(summary) < 10:
        summary = "Support ticket requires manual review."
    return {
        "category": "other",
        "priority": "medium",
        "summary": summary,
        "needsHumanReview": True,
    }


def triage_ticket(
    subject: str,
    body: str,
    prompt_version: str = "v3",
    model: Optional[str] = None,
    max_attempts: int = 3,
    timeout_s: float = 8.0,
    llm_caller: Optional[LlmCaller] = None,
) -> Dict[str, Any]:
    """Classify a ticket with strict schema validation, self-correcting retries, and safe fallback."""
    provider = get_llm_provider()
    active_model = model or get_default_model(provider)
    system_prompt = get_system_prompt(prompt_version)
    caller = llm_caller or _resolve_caller(provider)

    start_ns = time.monotonic_ns()
    last_error: Optional[str] = None
    last_raw: Optional[str] = None
    last_user_prompt = build_user_prompt(subject, body)

    for attempt in range(1, max_attempts + 1):
        user_prompt = build_user_prompt(subject, body, retry_error=last_error)
        last_user_prompt = user_prompt
        try:
            raw_response = caller(active_model, system_prompt, user_prompt, timeout_s)
            last_raw = raw_response
            validated = validate_triage_output(raw_response)
            latency_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
            return {
                "data": validated,
                "meta": {
                    "promptVersion": prompt_version,
                    "model": active_model,
                    "systemPrompt": system_prompt,
                    "userPrompt": user_prompt,
                    "rawResponse": raw_response,
                    "parsedOutput": validated,
                    "latencyMs": latency_ms,
                    "attempts": attempt,
                    "success": True,
                    "error": None,
                },
            }
        except (TriageValidationError, RuntimeError, TimeoutError, ValueError) as exc:
            last_error = str(exc)

    latency_ms = int((time.monotonic_ns() - start_ns) / 1_000_000)
    fallback = _build_fallback_output(subject)
    return {
        "data": fallback,
        "meta": {
            "promptVersion": prompt_version,
            "model": active_model,
            "systemPrompt": system_prompt,
            "userPrompt": last_user_prompt,
            "rawResponse": last_raw,
            "parsedOutput": None,
            "latencyMs": latency_ms,
            "attempts": max_attempts,
            "success": False,
            "error": last_error or "Unknown triage failure",
        },
    }
