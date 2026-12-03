import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import check  # noqa: E402

SPEC = os.path.join(ROOT, "examples", "transfer_openapi.yaml")
RULES = os.path.join(ROOT, "rules", "contract_dimensions.json")


def run(policy_name: str) -> dict:
    spec = check.load_spec(SPEC)
    policy = check.load_policy(os.path.join(ROOT, "examples", policy_name))
    with open(RULES, encoding="utf-8") as fh:
        rules = json.load(fh)
    return check.analyze(spec, policy, rules)


def dims(report, op_substr):
    op = next(r for r in report["operations"] if op_substr in r["operation"])
    return {d["dimension"]: d for d in op["dimensions"]}, op


class TestOperationParsing(unittest.TestCase):
    def test_all_operations_found(self):
        report = run("policy_conservative.json")
        ids = {r["operation"] for r in report["operations"]}
        self.assertIn("POST /accounts/{account_id}/transfer", ids)
        self.assertIn("GET /accounts/{account_id}", ids)
        self.assertIn("DELETE /accounts/{account_id}/sessions/{session_id}", ids)
        self.assertEqual(len(ids), 7)

    def test_ref_resolved_for_request_body(self):
        spec = check.load_spec(SPEC)
        ops = check.iter_operations(spec)
        transfer = next(o for o in ops if o.method == "POST" and o.path.endswith("/transfer"))
        self.assertTrue(transfer.has_numeric_body)

    def test_state_read_resolution(self):
        spec = check.load_spec(SPEC)
        ops = check.iter_operations(spec)
        transfer = next(o for o in ops if o.method == "POST" and o.path.endswith("/transfer"))
        sr = check.find_state_read(transfer, ops)
        self.assertIsNotNone(sr)
        self.assertEqual(sr.op_id, "GET /accounts/{account_id}")


class TestConservativePolicy(unittest.TestCase):
    def setUp(self):
        self.report = run("policy_conservative.json")

    def test_idempotency_blocked_by_policy(self):
        d, _ = dims(self.report, "/transfer")
        self.assertEqual(d["idempotency"]["status"], "UNIDENTIFIABLE_POLICY")
        self.assertIsNone(d["idempotency"]["bstar"])

    def test_missing_resource_blocked_by_policy(self):
        d, _ = dims(self.report, "/transfer")
        self.assertEqual(d["missing_resource_behavior"]["status"], "UNIDENTIFIABLE_POLICY")

    def test_amount_unit_cost(self):
        d, _ = dims(self.report, "/transfer")
        self.assertEqual(d["amount_unit"]["status"], "IDENTIFIABLE")
        self.assertEqual(d["amount_unit"]["bstar"], 2)  # 1 write + 1 state read

    def test_effect_timing_cost(self):
        d, _ = dims(self.report, "/transfer")
        self.assertEqual(d["effect_timing"]["bstar"], 2)

    def test_contract_coverage(self):
        _, op = dims(self.report, "/transfer")
        self.assertEqual(op["total_contracts"], 64)          # 2^6 dimensions
        self.assertEqual(op["distinguishable_contracts"], 16)  # 2^4 identifiable
        self.assertAlmostEqual(op["coverage"], 0.25)

    def test_price_of_safety_reported(self):
        pos = self.report["summary"]["price_of_safety"]
        pairs = {(p["operation"], p["dimension"]) for p in pos}
        self.assertIn(("POST /accounts/{account_id}/transfer", "idempotency"), pairs)
        self.assertIn(("POST /accounts/{account_id}/transfer", "missing_resource_behavior"), pairs)

    def test_response_channel_needs_no_state_read(self):
        d, _ = dims(self.report, "/transfer")
        self.assertEqual(d["error_envelope"]["channel"], "response")
        self.assertEqual(d["error_envelope"]["bstar"], 1)


class TestLoosePolicy(unittest.TestCase):
    def test_everything_identifiable(self):
        report = run("policy_loose.json")
        s = report["summary"]
        self.assertEqual(s["unidentifiable_policy"], 0)
        self.assertEqual(s["unidentifiable_structural"], 0)
        self.assertFalse(s["price_of_safety"])

    def test_idempotency_cost_under_loose_policy(self):
        report = run("policy_loose.json")
        d, _ = dims(report, "/transfer")
        self.assertEqual(d["idempotency"]["status"], "IDENTIFIABLE")
        self.assertEqual(d["idempotency"]["bstar"], 3)  # 2 writes + 1 read


class TestReadOnlyPolicy(unittest.TestCase):
    def test_writes_not_probeable(self):
        report = run("policy_readonly.json")
        d, op = dims(report, "/transfer")
        self.assertEqual(op["distinguishable_contracts"], 1)
        for value in d.values():
            self.assertEqual(value["status"], "UNIDENTIFIABLE_POLICY")

    def test_reads_still_probeable(self):
        report = run("policy_readonly.json")
        d, _ = dims(report, "GET /accounts/{account_id}/transactions")
        self.assertEqual(d["timestamp_unit"]["status"], "IDENTIFIABLE")


class TestStructuralUnidentifiability(unittest.TestCase):
    def test_no_state_read_means_no_unit_identification(self):
        spec = {
            "openapi": "3.0.3",
            "info": {"title": "write-only", "version": "1"},
            "paths": {
                "/transfer": {
                    "post": {
                        "requestBody": {
                            "content": {"application/json": {
                                "schema": {"type": "object",
                                           "properties": {"amount": {"type": "number"}}}}}
                        },
                        "responses": {"201": {"description": "ok"}},
                    }
                }
            },
        }
        with open(RULES, encoding="utf-8") as fh:
            rules = json.load(fh)
        report = check.analyze(spec, dict(check.DEFAULT_POLICY), rules)
        d, op = dims(report, "/transfer")
        self.assertEqual(d["amount_unit"]["status"], "UNIDENTIFIABLE_STRUCTURAL")
        self.assertEqual(d["amount_unit"]["missing_capability"], "state_read")
        # only response-observable dimensions survive: error_envelope x auth_scope
        self.assertEqual(op["distinguishable_contracts"], 4)
        self.assertLess(op["coverage"], 1.0)


class TestPrecedence(unittest.TestCase):
    def test_structural_dominates_policy(self):
        """No state channel -> structural, even if the policy also forbids repeats."""
        spec = {
            "openapi": "3.0.3",
            "info": {"title": "write-only", "version": "1"},
            "paths": {
                "/transfer": {
                    "post": {
                        "requestBody": {"content": {"application/json": {
                            "schema": {"type": "object",
                                       "properties": {"amount": {"type": "number"}}}}}},
                        "responses": {"201": {"description": "ok"}},
                    }
                }
            },
        }
        policy = dict(check.DEFAULT_POLICY)
        policy.update({"forbid_repeat_identical_write": True,
                       "forbid_write_to_missing_resource": True})
        with open(RULES, encoding="utf-8") as fh:
            rules = json.load(fh)
        report = check.analyze(spec, policy, rules)
        d, _ = dims(report, "/transfer")
        self.assertEqual(d["idempotency"]["status"], "UNIDENTIFIABLE_STRUCTURAL")
        self.assertEqual(d["idempotency"]["taxonomy"], "STRUCTURAL")


class TestBudgetLimit(unittest.TestCase):
    def test_budget_limit_marks_dimension(self):
        spec = check.load_spec(SPEC)
        policy = dict(check.DEFAULT_POLICY)
        policy.update({"max_calls": 1})
        with open(RULES, encoding="utf-8") as fh:
            rules = json.load(fh)
        report = check.analyze(spec, policy, rules)
        d, _ = dims(report, "/transfer")
        self.assertEqual(d["amount_unit"]["status"], "BUDGET_LIMITED")
        self.assertEqual(d["amount_unit"]["bstar"], 2)


class TestTaxonomyAndCoverage(unittest.TestCase):
    def test_taxonomy_breakdown(self):
        report = run("policy_conservative.json")
        tax = report["summary"]["taxonomy"]
        self.assertEqual(tax["STRUCTURAL"], 0)
        self.assertEqual(tax["SAFETY"], 4)
        self.assertEqual(tax["BUDGET"], 0)

    def test_safe_identification_coverage(self):
        report = run("policy_conservative.json")
        s = report["summary"]
        expected = s["identifiable"] / s["dimensions_checked"]
        self.assertAlmostEqual(s["safe_identification_coverage"], expected, places=3)

    def test_principle_coverage_separates_from_sic_under_budget(self):
        spec = check.load_spec(SPEC)
        policy = dict(check.DEFAULT_POLICY)
        policy.update({"max_calls": 1})
        with open(RULES, encoding="utf-8") as fh:
            rules = json.load(fh)
        report = check.analyze(spec, policy, rules)
        s = report["summary"]
        self.assertEqual(s["taxonomy"]["BUDGET"], s["budget_limited"])
        self.assertGreater(s["taxonomy"]["BUDGET"], 0)
        self.assertGreater(s["principle_coverage"], s["safe_identification_coverage"])

    def test_dimension_carries_taxonomy(self):
        report = run("policy_conservative.json")
        d, _ = dims(report, "/transfer")
        self.assertEqual(d["idempotency"]["taxonomy"], "SAFETY")
        self.assertIsNone(d["error_envelope"]["taxonomy"])


class TestReportShape(unittest.TestCase):
    def test_json_round_trip(self):
        report = run("policy_conservative.json")
        blob = json.dumps(report)
        again = json.loads(blob)
        self.assertEqual(again["schema"], "identifiability.report.v1")
        self.assertIn("probe_plan", again)
        self.assertTrue(again["probe_plan"])

    def test_text_rendering_contains_markers(self):
        report = run("policy_conservative.json")
        text = check.render_text(report)
        self.assertIn("[ok]", text)
        self.assertIn("[!!]", text)
        self.assertIn("Price of safety", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
