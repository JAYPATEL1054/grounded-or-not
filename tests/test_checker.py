"""Regression tests for the public Python function, CLI, and fictional examples."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from checker import check_groundedness


ROOT = Path(__file__).resolve().parents[1]


class CheckerTests(unittest.TestCase):
    def assert_single_verdict(self, reference, answer, expected):
        result = check_groundedness(reference, answer)
        self.assertEqual([claim["verdict"] for claim in result["claims"]], [expected])
        return result["claims"][0]

    def test_fictional_examples_and_result_contract(self):
        examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
        for case in examples:
            with self.subTest(case=case["name"]):
                result = check_groundedness(case["reference"], case["answer"])
                claims, summary = result["claims"], result["summary"]
                verdicts = [claim["verdict"] for claim in claims]
                self.assertEqual(verdicts, case["expected_verdicts"])
                self.assertEqual(summary["overall_verdict"], case["expected_overall"])
                self.assertEqual(summary["total"], len(claims))
                for label in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"):
                    self.assertEqual(summary[label.lower()], verdicts.count(label))
                self.assertAlmostEqual(
                    summary["groundedness_score"], 100 * verdicts.count("SUPPORTED") / len(claims)
                )
                for claim in claims:
                    self.assertTrue(claim["claim"].strip())
                    self.assertIn(claim["claim"], case["answer"])
                    self.assertTrue(claim["explanation"].strip())
                    if claim["verdict"] in {"SUPPORTED", "CONTRADICTED", "UNCERTAIN"}:
                        self.assertTrue(claim["evidence"])
                    if claim["evidence"]:
                        self.assertIn(claim["evidence"], case["reference"])
                    if claim["similarity"] is not None:
                        self.assertGreaterEqual(claim["similarity"], 0)
                        self.assertLessEqual(claim["similarity"], 1)

    def test_amount_cannot_move_between_services(self):
        claim = self.assert_single_verdict(
            "The engraving fee is $24. The wrapping fee is $9.",
            "The wrapping fee is $24.",
            "CONTRADICTED",
        )
        self.assertIn("wrapping fee is $9", claim["evidence"])

    def test_percentage_date_and_duration_conflicts(self):
        pairs = [
            ("The archive discount is 15%.", "The archive discount is 20%."),
            ("Enrollment closes on May 15, 2028.", "Enrollment closes on May 16, 2028."),
            ("The inspection lasts 12 hours.", "The inspection lasts 12 days."),
        ]
        for reference, answer in pairs:
            with self.subTest(answer=answer):
                self.assert_single_verdict(reference, answer, "CONTRADICTED")

    def test_negation_in_the_answer(self):
        self.assert_single_verdict(
            "Paper tickets are transferable.", "Paper tickets are not transferable.", "CONTRADICTED"
        )

    def test_unsupported_addition_in_one_claim(self):
        self.assert_single_verdict(
            "We ship replacement tags.", "We ship replacement tags internationally.", "UNSUPPORTED"
        )

    def test_off_topic(self):
        self.assert_single_verdict(
            "The workshop accepts copper tokens.", "Owls sleep in the oak tree.", "UNSUPPORTED"
        )

    def test_conflicting_evidence_is_inconclusive(self):
        result = check_groundedness(
            "The storage fee is $8. The storage fee is $10.", "The storage fee is $8."
        )
        self.assertEqual(result["claims"][0]["verdict"], "UNCERTAIN")
        self.assertEqual(result["summary"]["overall_verdict"], "Inconclusive")

    def test_upper_bound_cannot_prove_an_exact_duration(self):
        result = check_groundedness(
            "Inspection takes at most 14 days.", "Inspection takes exactly 8 days."
        )
        # Eight days is possible. The policy does not promise that duration.
        self.assertIn(result["claims"][0]["verdict"], {"UNCERTAIN", "UNSUPPORTED"})

    def test_permission_scope_and_explicit_deadlines(self):
        reference = "Returns are permitted within 14 days."
        report = check_groundedness(reference, "Returns are permitted within 7 days.")
        self.assertIn(report["claims"][0]["verdict"], {"SUPPORTED", "UNCERTAIN"})
        report = check_groundedness(reference, "Returns are permitted within 30 days.")
        self.assertIn(report["claims"][0]["verdict"], {"UNCERTAIN", "UNSUPPORTED"})
        self.assert_single_verdict(
            "Returns are permitted only within 14 days.",
            "Returns are permitted only within 30 days.",
            "CONTRADICTED",
        )

    def test_explicit_exception(self):
        self.assert_single_verdict(
            "Returns are permitted except for engraved rings.",
            "Returns are permitted for engraved rings.",
            "CONTRADICTED",
        )

    def test_abbreviations_and_decimals_remain_intact(self):
        sentence = "Dr. Ivo handles repairs for $7.50."
        claim = self.assert_single_verdict(sentence, sentence, "SUPPORTED")
        self.assertIn("Dr. Ivo", claim["claim"])
        self.assertIn("$7.50", claim["claim"])

    def test_shared_subject_compound(self):
        answer = "Members can borrow tools and reserve lockers."
        reference = "Members can borrow tools. Members can reserve lockers."
        claims = check_groundedness(reference, answer)["claims"]
        self.assertEqual([claim["verdict"] for claim in claims], ["SUPPORTED", "SUPPORTED"])
        self.assertIn("borrow tools", claims[0]["claim"])
        self.assertIn("reserve lockers", claims[1]["claim"])
        for claim in claims:
            self.assertIn(claim["claim"], answer)

    def test_empty_reference(self):
        with self.assertRaises(ValueError):
            check_groundedness(" \n ", "The voucher is valid.")

    def test_missing_or_changed_qualifiers_prevent_support(self):
        cases = [
            ("Members receive 10% off on $50 purchases.", "Members receive 10% off on purchases."),
            ("Locker rental costs $20 for 2 days.", "Locker rental costs $20."),
            ("The voucher is valid for 5 days.", "The voucher is valid in 5 days."),
            ("Members are billed by the club.", "Members billed the club."),
            ("Members shall return badges.", "Members return badges."),
            ("Kits qualify for refunds. This does not apply to opened kits.", "Kits qualify for refunds."),
            ("Kits qualify for refunds\nThis does not apply to opened kits.", "Kits qualify for refunds."),
            ("3 members receive passes.", "Members receive 3 passes."),
        ]
        for reference, answer in cases:
            with self.subTest(answer=answer):
                result = check_groundedness(reference, answer)
                self.assertIn(result["claims"][0]["verdict"], {"UNSUPPORTED", "UNCERTAIN"})

    def test_equivalent_durations_and_numeric_bounds(self):
        self.assert_single_verdict("Repairs take 48 hours.", "Repairs take 2 days.", "SUPPORTED")
        self.assert_single_verdict(
            "Shipping takes no more than 4 days.", "Shipping takes up to 4 days.", "SUPPORTED"
        )

    def test_active_prohibition(self):
        self.assert_single_verdict(
            "The club prohibits transfers.", "The club allows transfers.", "CONTRADICTED"
        )

    def test_empty_answer(self):
        result = check_groundedness("The voucher is valid.", "\n ")
        self.assertEqual(result["claims"], [])
        summary = result["summary"]
        for key in ("total", "supported", "unsupported", "contradicted", "uncertain"):
            self.assertEqual(summary[key], 0)
        self.assertIsNone(summary["groundedness_score"])
        self.assertEqual(summary["overall_verdict"], "Inconclusive")

    def test_questions_and_courtesies_are_not_claims(self):
        result = check_groundedness("The ticket costs $5.", "Hello! How much is a ticket? Thank you.")
        self.assertEqual(result["summary"]["total"], 0)
        self.assertIsNone(result["summary"]["groundedness_score"])

    def test_cli_matches_python_with_utf8_files(self):
        with tempfile.TemporaryDirectory() as folder:
            reference_path = Path(folder) / "policy.txt"
            answer_path = Path(folder) / "answer.txt"
            reference = "Brume Café sells stamps. The booklet fee is €8."
            answer = "The booklet fee is €8."
            reference_path.write_text(reference, encoding="utf-8")
            answer_path.write_text(answer, encoding="utf-8")
            process = subprocess.run(
                [sys.executable, str(ROOT / "checker.py"), "--reference", str(reference_path),
                 "--answer", str(answer_path)],
                capture_output=True, check=True,
            )
            self.assertEqual(json.loads(process.stdout), check_groundedness(reference, answer))


if __name__ == "__main__":
    unittest.main()
