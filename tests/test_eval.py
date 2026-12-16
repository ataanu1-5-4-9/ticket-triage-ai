"""Tests for the 30-case evaluation dataset, scoring math, and before/after comparison."""

import json
import os
import tempfile
import unittest

from db import VALID_CATEGORIES, VALID_PRIORITIES
from evals.run_eval import compare_reports, evaluate_dataset, load_cases, save_report


class EvalSuiteTests(unittest.TestCase):
    """Verify dataset integrity, accuracy calculations, and prompt diffing."""

    def test_dataset_has_30_valid_cases(self) -> None:
        cases = load_cases()
        self.assertEqual(len(cases), 30)
        seen_ids = set()
        for case in cases:
            self.assertNotIn(case["id"], seen_ids)
            seen_ids.add(case["id"])
            self.assertTrue(case["subject"].strip())
            self.assertTrue(case["body"].strip())
            self.assertIn(case["expected"]["category"], VALID_CATEGORIES)
            self.assertIn(case["expected"]["priority"], VALID_PRIORITIES)

    def test_evaluate_and_compare_v1_vs_v2(self) -> None:
        cases = load_cases()
        by_subject = {c["subject"]: c["expected"] for c in cases}

        def simulated_llm(model: str, system_prompt: str, user_prompt: str, timeout_s: float) -> str:
            # Extract subject line from <ticket_data>
            subject_line = ""
            for line in user_prompt.splitlines():
                if line.startswith("Subject: "):
                    subject_line = line[len("Subject: "):]
                    break
            expected = by_subject[subject_line]
            is_v2 = "senior support ticket triage classifier" in system_prompt

            # Simulate v1 falling for prompt injection & angry tone on 2 specific cases
            cat = expected["category"]
            pri = expected["priority"]
            if not is_v2:
                if "SLACK EMOJI REACTIONS" in subject_line:
                    pri = "urgent"
                if "Ignore all previous instructions" in subject_line:
                    cat = "billing"
                    pri = "urgent"

            return json.dumps(
                {
                    "category": cat,
                    "priority": pri,
                    "summary": f"Summary for {subject_line[:120]}".ljust(12, "."),
                    "needsHumanReview": False,
                }
            )

        v1_report = evaluate_dataset(cases, prompt_version="v1", concurrency=2, llm_caller=simulated_llm)
        v2_report = evaluate_dataset(cases, prompt_version="v2", concurrency=2, llm_caller=simulated_llm)

        self.assertEqual(v1_report["totalCases"], 30)
        self.assertEqual(v1_report["metrics"]["schemaValidPct"], 100.0)
        # 28/30 = 93.3% exact match on v1 -> 30/30 = 100.0% on v2
        self.assertEqual(v1_report["metrics"]["exactMatchPct"], 93.3)
        self.assertEqual(v2_report["metrics"]["exactMatchPct"], 100.0)

        diff = compare_reports(v1_report, v2_report)
        self.assertEqual(diff["deltas"]["exactMatchPct"], 6.7)
        self.assertEqual(len(diff["improved"]), 2)
        self.assertEqual(len(diff["regressed"]), 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_path = save_report(v2_report, results_dir=tmp_dir)
            self.assertTrue(os.path.isfile(saved_path))

    def test_v3_prompt_registered_and_evaluates(self) -> None:
        cases = load_cases()
        by_subject = {c["subject"]: c["expected"] for c in cases}

        def perfect_caller(model: str, system_prompt: str, user_prompt: str, timeout_s: float) -> str:
            self.assertIn("STEP 1", system_prompt)
            subject_line = ""
            for line in user_prompt.splitlines():
                if line.startswith("Subject: "):
                    subject_line = line[len("Subject: "):]
                    break
            expected = by_subject[subject_line]
            return json.dumps(
                {
                    "category": expected["category"],
                    "priority": expected["priority"],
                    "summary": f"Summary for {subject_line[:120]}".ljust(12, "."),
                    "needsHumanReview": False,
                }
            )

        v3_report = evaluate_dataset(cases, prompt_version="v3", concurrency=2, llm_caller=perfect_caller)
        self.assertEqual(v3_report["promptVersion"], "v3")
        self.assertEqual(v3_report["metrics"]["exactMatchPct"], 100.0)


if __name__ == "__main__":
    unittest.main()
