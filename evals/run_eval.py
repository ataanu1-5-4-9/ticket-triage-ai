"""Evaluation runner and before/after prompt comparison for Support Ticket Triage AI."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from triage_service import LlmCaller, get_default_model, triage_ticket  # noqa: E402

DEFAULT_CASES_PATH = os.path.join(os.path.dirname(__file__), "triage_cases.json")
DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def load_cases(cases_path: str = DEFAULT_CASES_PATH) -> List[Dict[str, Any]]:
    """Load evaluation test cases from JSON."""
    with open(cases_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON array.")
    return data


def _evaluate_single_case(
    case: Dict[str, Any],
    prompt_version: str,
    model: Optional[str],
    llm_caller: Optional[LlmCaller],
) -> Dict[str, Any]:
    res = triage_ticket(
        subject=case["subject"],
        body=case["body"],
        prompt_version=prompt_version,
        model=model,
        llm_caller=llm_caller,
    )
    actual = res["data"]
    meta = res["meta"]
    expected = case["expected"]

    cat_ok = actual["category"] == expected["category"]
    pri_ok = actual["priority"] == expected["priority"]
    return {
        "id": case["id"],
        "tags": case.get("tags", []),
        "expected": expected,
        "actual": {
            "category": actual["category"],
            "priority": actual["priority"],
            "summary": actual["summary"],
            "needsHumanReview": actual["needsHumanReview"],
        },
        "categoryMatch": cat_ok,
        "priorityMatch": pri_ok,
        "exactMatch": cat_ok and pri_ok,
        "schemaValid": bool(meta["success"]),
        "attempts": meta["attempts"],
        "latencyMs": meta["latencyMs"],
        "error": meta["error"],
    }


def evaluate_dataset(
    cases: List[Dict[str, Any]],
    prompt_version: str = "v1",
    concurrency: int = 3,
    model: Optional[str] = None,
    llm_caller: Optional[LlmCaller] = None,
) -> Dict[str, Any]:
    """Run triage evaluation across all cases and compute aggregate accuracy metrics."""
    total = len(cases)
    if total == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    indexed_results: Dict[str, Dict[str, Any]] = {}
    workers = max(1, concurrency)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_id = {
            pool.submit(_evaluate_single_case, case, prompt_version, model, llm_caller): case["id"]
            for case in cases
        }
        for future in as_completed(future_to_id):
            row = future.result()
            indexed_results[row["id"]] = row

    ordered_results = [indexed_results[c["id"]] for c in cases]
    schema_valid = sum(1 for r in ordered_results if r["schemaValid"])
    cat_hits = sum(1 for r in ordered_results if r["categoryMatch"])
    pri_hits = sum(1 for r in ordered_results if r["priorityMatch"])
    exact_hits = sum(1 for r in ordered_results if r["exactMatch"])
    retried = sum(1 for r in ordered_results if r["attempts"] > 1)
    avg_latency = round(sum(r["latencyMs"] for r in ordered_results) / total, 1)

    return {
        "promptVersion": prompt_version,
        "model": model or get_default_model(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "totalCases": total,
        "metrics": {
            "schemaValidPct": round((schema_valid / total) * 100, 1),
            "categoryAccuracyPct": round((cat_hits / total) * 100, 1),
            "priorityAccuracyPct": round((pri_hits / total) * 100, 1),
            "exactMatchPct": round((exact_hits / total) * 100, 1),
            "retryRatePct": round((retried / total) * 100, 1),
            "avgLatencyMs": avg_latency,
        },
        "results": ordered_results,
    }


def save_report(report: Dict[str, Any], results_dir: str = DEFAULT_RESULTS_DIR) -> str:
    """Persist an evaluation report JSON file and return its path."""
    os.makedirs(results_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{report['promptVersion']}-{stamp}.json"
    out_path = os.path.join(results_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return out_path


def compare_reports(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Compute metric deltas and case-level flips between two evaluation reports."""
    b_metrics = before["metrics"]
    a_metrics = after["metrics"]
    deltas = {
        key: round(a_metrics[key] - b_metrics[key], 1)
        for key in b_metrics
    }

    before_by_id = {r["id"]: r for r in before["results"]}
    after_by_id = {r["id"]: r for r in after["results"]}

    improved: List[Dict[str, Any]] = []
    regressed: List[Dict[str, Any]] = []
    for case_id, b_row in before_by_id.items():
        a_row = after_by_id.get(case_id)
        if not a_row:
            continue
        if not b_row["exactMatch"] and a_row["exactMatch"]:
            improved.append({"id": case_id, "before": b_row["actual"], "after": a_row["actual"]})
        elif b_row["exactMatch"] and not a_row["exactMatch"]:
            regressed.append(
                {
                    "id": case_id,
                    "expected": a_row["expected"],
                    "before": b_row["actual"],
                    "after": a_row["actual"],
                }
            )

    return {
        "beforeVersion": before["promptVersion"],
        "afterVersion": after["promptVersion"],
        "deltas": deltas,
        "improved": improved,
        "regressed": regressed,
    }


def print_report(report: Dict[str, Any]) -> None:
    """Print a concise human-readable evaluation summary."""
    m = report["metrics"]
    print(f"\n=== Eval Report: prompt={report['promptVersion']} model={report['model']} ({report['totalCases']} cases) ===")
    print(f"Schema Valid:      {m['schemaValidPct']:.1f}%")
    print(f"Category Accuracy: {m['categoryAccuracyPct']:.1f}%")
    print(f"Priority Accuracy: {m['priorityAccuracyPct']:.1f}%")
    print(f"Exact Match Rate:  {m['exactMatchPct']:.1f}%")
    print(f"Retry Rate:        {m['retryRatePct']:.1f}%")
    print(f"Avg Latency:       {m['avgLatencyMs']:.1f} ms")

    failures = [r for r in report["results"] if not r["exactMatch"]]
    if failures:
        print(f"\nFailed Cases ({len(failures)}):")
        for r in failures:
            exp = f"{r['expected']['category']}/{r['expected']['priority']}"
            got = f"{r['actual']['category']}/{r['actual']['priority']}"
            err_note = f" [error: {r['error']}]" if r["error"] else ""
            print(f"  - {r['id']}: got {got}, expected {exp}{err_note}")
    else:
        print("\nAll cases passed!")


def print_comparison(before: Dict[str, Any], after: Dict[str, Any], diff: Dict[str, Any]) -> None:
    """Print side-by-side comparison table between two prompt runs."""
    print(f"\n=== Prompt Comparison: {diff['beforeVersion']} -> {diff['afterVersion']} ===")
    rows: List[Tuple[str, str, str]] = [
        ("Schema Valid %", "schemaValidPct", "%"),
        ("Category Accuracy %", "categoryAccuracyPct", "%"),
        ("Priority Accuracy %", "priorityAccuracyPct", "%"),
        ("Exact Match %", "exactMatchPct", "%"),
        ("Retry Rate %", "retryRatePct", "%"),
        ("Avg Latency", "avgLatencyMs", " ms"),
    ]
    for label, key, unit in rows:
        b_val = before["metrics"][key]
        a_val = after["metrics"][key]
        d_val = diff["deltas"][key]
        sign = "+" if d_val > 0 else ""
        print(f"  {label:<22} {b_val:>6}{unit}  ->  {a_val:>6}{unit}   ({sign}{d_val}{unit})")

    print(f"\nImproved (FAIL -> PASS): {len(diff['improved'])}")
    for item in diff["improved"]:
        print(
            f"  + {item['id']}: {item['before']['category']}/{item['before']['priority']} "
            f"-> {item['after']['category']}/{item['after']['priority']}"
        )

    print(f"Regressed (PASS -> FAIL): {len(diff['regressed'])}")
    for item in diff["regressed"]:
        print(
            f"  - {item['id']}: got {item['after']['category']}/{item['after']['priority']}, "
            f"expected {item['expected']['category']}/{item['expected']['priority']}"
        )


def check_thresholds(
    report: Dict[str, Any],
    min_schema_valid: Optional[float] = None,
    min_exact_match: Optional[float] = None,
) -> List[str]:
    """Return threshold failure messages if report metrics fall below CI gates."""
    failures: List[str] = []
    metrics = report["metrics"]
    if min_schema_valid is not None and metrics["schemaValidPct"] < min_schema_valid:
        failures.append(
            f"schemaValidPct {metrics['schemaValidPct']:.1f}% < required {min_schema_valid:.1f}%"
        )
    if min_exact_match is not None and metrics["exactMatchPct"] < min_exact_match:
        failures.append(
            f"exactMatchPct {metrics['exactMatchPct']:.1f}% < required {min_exact_match:.1f}%"
        )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-case triage evaluation suite.")
    parser.add_argument("--prompt", default="v1", help="Prompt version to evaluate (default: v1)")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="Run and compare two prompt versions")
    parser.add_argument("--compare-files", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"), help="Compare two saved eval JSON files")
    parser.add_argument("--cases", default=DEFAULT_CASES_PATH, help="Path to evaluation cases JSON")
    parser.add_argument("--concurrency", type=int, default=3, help="Max concurrent LLM calls (default: 3)")
    parser.add_argument("--model", default=None, help="Override configured model name")
    parser.add_argument("--min-schema-valid", type=float, default=None, help="Fail with exit code 1 if schemaValidPct is below this")
    parser.add_argument("--min-exact-match", type=float, default=None, help="Fail with exit code 1 if exactMatchPct is below this")
    parser.add_argument("--save", action="store_true", help="Save JSON report(s) to evals/results/")
    args = parser.parse_args()

    if args.compare_files:
        with open(args.compare_files[0], "r", encoding="utf-8") as f1:
            before = json.load(f1)
        with open(args.compare_files[1], "r", encoding="utf-8") as f2:
            after = json.load(f2)
        print_report(before)
        print_report(after)
        diff = compare_reports(before, after)
        print_comparison(before, after, diff)
        return

    cases = load_cases(args.cases)

    if args.compare:
        v_before, v_after = args.compare
        before = evaluate_dataset(cases, prompt_version=v_before, concurrency=args.concurrency, model=args.model)
        after = evaluate_dataset(cases, prompt_version=v_after, concurrency=args.concurrency, model=args.model)
        print_report(before)
        print_report(after)
        diff = compare_reports(before, after)
        print_comparison(before, after, diff)
        if args.save:
            p1 = save_report(before)
            p2 = save_report(after)
            print(f"\nSaved reports:\n  {p1}\n  {p2}")
        gate_failures = check_thresholds(after, args.min_schema_valid, args.min_exact_match)
        if gate_failures:
            print(f"\nCI Gate Failed: {'; '.join(gate_failures)}", file=sys.stderr)
            sys.exit(1)
        return

    report = evaluate_dataset(cases, prompt_version=args.prompt, concurrency=args.concurrency, model=args.model)
    print_report(report)
    if args.save:
        out_path = save_report(report)
        print(f"\nSaved report: {out_path}")
    gate_failures = check_thresholds(report, args.min_schema_valid, args.min_exact_match)
    if gate_failures:
        print(f"\nCI Gate Failed: {'; '.join(gate_failures)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
