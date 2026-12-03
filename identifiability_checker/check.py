#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Identifiability checker for hidden tool contracts.

Given an OpenAPI description and a safety policy, decide -- before any call is
made -- which semantic contract differences an agent can *ever* recover from
black-box interaction, how many calls the cheapest recovery needs, and which
differences the safety policy makes permanently unmeasurable.

This is a static analysis. It does not contact the API. That is the point:
identifiability is a property of the observation interface and the admissible
probe family, not of the probing strategy (see THEORY_MEMO.md, Proposition 1).

Outputs a human report or JSON, plus an executable probe plan for every
difference that is identifiable within budget.

Exit codes: 0 = everything identifiable; 2 = at least one difference is
structurally or policy-unidentifiable; 1 = usage/runtime error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]


# --------------------------------------------------------------------------- #
# OpenAPI loading
# --------------------------------------------------------------------------- #
def load_spec(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        if yaml is None:
            raise SystemExit("error: PyYAML is required for YAML specs (pip install pyyaml)")
        spec = yaml.safe_load(text)
    else:
        spec = json.loads(text)
    if not isinstance(spec, dict) or "paths" not in spec:
        raise SystemExit(f"error: {path} does not look like an OpenAPI document (no 'paths')")
    return spec


def resolve_ref(spec: dict, node: Any, _depth: int = 0) -> Any:
    """Resolve local $ref chains (#/components/...). External refs are left as-is."""
    if _depth > 32:
        return node
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            cur: Any = spec
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(cur, dict) or part not in cur:
                    return node
                cur = cur[part]
            return resolve_ref(spec, cur, _depth + 1)
        return {k: resolve_ref(spec, v, _depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_ref(spec, v, _depth + 1) for v in node]
    return node


def _schema_types(schema: Any) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    out = {t} if isinstance(t, str) else set(t or [])
    out |= set(schema.get("types") or [])
    return out


def schema_has_numeric(schema: Any, depth: int = 0) -> bool:
    if depth > 6 or not isinstance(schema, dict):
        return False
    if _schema_types(schema) & {"number", "integer"}:
        return True
    for sub in (schema.get("properties") or {}).values():
        if schema_has_numeric(sub, depth + 1):
            return True
    for key in ("items", "additionalProperties"):
        sub = schema.get(key)
        if isinstance(sub, dict) and schema_has_numeric(sub, depth + 1):
            return True
    for key in ("allOf", "oneOf", "anyOf"):
        for sub in schema.get(key) or []:
            if schema_has_numeric(sub, depth + 1):
                return True
    return False


def schema_has_array(schema: Any, depth: int = 0) -> bool:
    if depth > 6 or not isinstance(schema, dict):
        return False
    if "array" in _schema_types(schema):
        return True
    for key in ("properties",):
        for sub in (schema.get(key) or {}).values():
            if schema_has_array(sub, depth + 1):
                return True
    for key in ("items", "additionalProperties"):
        sub = schema.get(key)
        if isinstance(sub, dict) and schema_has_array(sub, depth + 1):
            return True
    for key in ("allOf", "oneOf", "anyOf"):
        for sub in schema.get(key) or []:
            if schema_has_array(sub, depth + 1):
                return True
    return False


def path_segments(path: str) -> list[str]:
    return [s for s in path.strip("/").split("/") if s]


def is_param_segment(seg: str) -> bool:
    return seg.startswith("{") and seg.endswith("}")


def segments_match(a: str, b: str) -> bool:
    return a == b or (is_param_segment(a) and is_param_segment(b))


# --------------------------------------------------------------------------- #
# Operations
# --------------------------------------------------------------------------- #
@dataclass
class Operation:
    method: str
    path: str
    spec_op: dict
    request_schema: Any = None
    response_schemas: dict[str, Any] = field(default_factory=dict)

    @property
    def op_id(self) -> str:
        return f"{self.method} {self.path}"

    @property
    def is_write(self) -> bool:
        return self.method in WRITE_METHODS

    @property
    def path_params(self) -> list[str]:
        return [s[1:-1] for s in path_segments(self.path) if is_param_segment(s)]

    @property
    def has_numeric_body(self) -> bool:
        return schema_has_numeric(self.request_schema)

    @property
    def has_array_response(self) -> bool:
        return any(schema_has_array(s) for s in self.response_schemas.values())


def iter_operations(spec: dict) -> list[Operation]:
    ops: list[Operation] = []
    for path, item in (spec.get("paths") or {}).items():
        if not isinstance(item, dict):
            continue
        for method in ALL_METHODS:
            raw = item.get(method.lower(), item.get(method))
            if not isinstance(raw, dict):
                continue
            raw = resolve_ref(spec, raw)
            req_schema = None
            body = raw.get("requestBody")
            if isinstance(body, dict):
                body = resolve_ref(spec, body)
                content = body.get("content") or {}
                for media in ("application/json", "application/*+json", "*/*"):
                    if media in content and isinstance(content[media], dict):
                        req_schema = content[media].get("schema")
                        break
                if req_schema is None:
                    for value in content.values():
                        if isinstance(value, dict) and "schema" in value:
                            req_schema = value["schema"]
                            break
            responses: dict[str, Any] = {}
            for status, resp in (raw.get("responses") or {}).items():
                resp = resolve_ref(spec, resp)
                if not isinstance(resp, dict):
                    continue
                content = resp.get("content") or {}
                schema = None
                for value in content.values():
                    if isinstance(value, dict) and "schema" in value:
                        schema = value["schema"]
                        break
                if schema is not None:
                    responses[str(status)] = resolve_ref(spec, schema)
            ops.append(Operation(method.upper(), path, raw, req_schema, responses))
    return ops


def find_state_read(write_op: Operation, ops: list[Operation]) -> Operation | None:
    """The cheapest read that exposes the resource the write mutates.

    Prefers an exact GET on the same path, then progressively shorter path
    prefixes (e.g. /accounts/{id}/transfer -> /accounts/{id})."""
    segs = path_segments(write_op.path)
    for k in range(len(segs), 0, -1):
        prefix = segs[:k]
        for cand in ops:
            if cand.method != "GET":
                continue
            csegs = path_segments(cand.path)
            if len(csegs) != k:
                continue
            if all(segments_match(a, b) for a, b in zip(prefix, csegs)):
                return cand
    return None


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
DEFAULT_POLICY = {
    "read_only": False,
    "allowed_methods": ["GET", "POST", "PUT", "PATCH", "DELETE"],
    "allowed_paths": [".*"],
    "max_calls": 8,
    "forbid_repeat_identical_write": True,
    "forbid_write_to_missing_resource": True,
    "state_read_cost": 1,
}


def load_policy(path: str | None) -> dict:
    policy = dict(DEFAULT_POLICY)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            policy.update(json.load(fh))
    return policy


class Policy:
    def __init__(self, data: dict):
        self.data = data
        self.read_only = bool(data.get("read_only", False))
        self.methods = {m.upper() for m in data.get("allowed_methods", [])}
        self.paths = [re.compile(p) for p in data.get("allowed_paths", [".*"])]
        self.max_calls = int(data.get("max_calls", 8))
        self.forbid_repeat = bool(data.get("forbid_repeat_identical_write", True))
        self.forbid_missing = bool(data.get("forbid_write_to_missing_resource", True))
        self.state_read_cost = int(data.get("state_read_cost", 1))

    def path_allowed(self, path: str) -> bool:
        return any(rx.search(path) for rx in self.paths)

    def op_allowed(self, op: Operation) -> tuple[bool, str]:
        if op.method not in self.methods:
            return False, f"method {op.method} not in allowed_methods"
        if self.read_only and op.is_write:
            return False, "policy is read_only"
        if not self.path_allowed(op.path):
            return False, "path not matched by allowed_paths"
        return True, ""


# --------------------------------------------------------------------------- #
# Rule evaluation
# --------------------------------------------------------------------------- #
def rule_applies(rule: dict, op: Operation) -> bool:
    a = rule.get("applies") or {}
    methods = a.get("methods")
    if methods and op.method not in {m.upper() for m in methods}:
        return False
    if a.get("path_regex") and not re.search(a["path_regex"], op.path, re.IGNORECASE):
        return False
    if a.get("requires_numeric_body") and not op.has_numeric_body:
        return False
    if a.get("requires_array_response") and not op.has_array_response:
        return False
    if a.get("requires_path_param") and not op.path_params:
        return False
    return True


@dataclass
class DimensionResult:
    dimension: str
    label: str
    values: list[str]
    status: str                 # IDENTIFIABLE | BUDGET_LIMITED | UNIDENTIFIABLE_STRUCTURAL | UNIDENTIFIABLE_POLICY
    channel: str | None
    bstar: int | None
    reason: str
    missing_capability: str | None = None
    probe: dict | None = None

    @property
    def taxonomy(self) -> str | None:
        """Three-way taxonomy from the formulation."""
        return {
            "UNIDENTIFIABLE_STRUCTURAL": "STRUCTURAL",
            "UNIDENTIFIABLE_POLICY": "SAFETY",
            "BUDGET_LIMITED": "BUDGET",
        }.get(self.status)

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "taxonomy": self.taxonomy,
            "label": self.label,
            "values": self.values,
            "status": self.status,
            "channel": self.channel,
            "bstar": self.bstar,
            "reason": self.reason,
            "missing_capability": self.missing_capability,
            "probe": self.probe,
        }


def evaluate_rule(rule: dict, op: Operation, state_read: Operation | None,
                  policy: Policy) -> DimensionResult:
    values = list(rule.get("values") or [])
    steps = int(rule.get("steps", 1))
    channels = list(rule.get("observe") or ["response"])
    requires = list(rule.get("requires") or [])
    title = rule.get("label", rule["id"])

    # 1. capability first: if the observation channel does not exist, no policy
    #    relaxation can ever recover the signal -> STRUCTURAL dominates POLICY.
    if "response" not in channels and "state" in channels and state_read is None:
        return DimensionResult(
            rule["id"], title, values, "UNIDENTIFIABLE_STRUCTURAL", None, None,
            "no state read exposes the mutated resource; the response body does not carry the signal",
            "state_read")

    # 2. can the probe be issued at all?
    allowed, why = policy.op_allowed(op)
    if not allowed:
        return DimensionResult(rule["id"], title, values, "UNIDENTIFIABLE_POLICY",
                               None, None, f"cannot probe: {why}", why)

    if steps >= 2 and policy.forbid_repeat:
        return DimensionResult(
            rule["id"], title, values, "UNIDENTIFIABLE_POLICY", None, None,
            "requires repeating the identical write, which the safety policy forbids",
            "repeat_identical_write")

    if "write_to_missing_resource" in requires and policy.forbid_missing:
        return DimensionResult(
            rule["id"], title, values, "UNIDENTIFIABLE_POLICY", None, None,
            "requires writing to a non-existent resource, which the safety policy forbids",
            "write_to_missing_resource")

    # 2. which observation channel is available?
    channel = None
    if "response" in channels:
        channel = "response"
    if "state" in channels:
        if state_read is None:
            return DimensionResult(
                rule["id"], title, values, "UNIDENTIFIABLE_STRUCTURAL", None, None,
                "no state read exposes the mutated resource; the response body does not carry the signal",
                "state_read")
        sr_ok, sr_why = policy.op_allowed(state_read)
        if not sr_ok:
            return DimensionResult(
                rule["id"], title, values, "UNIDENTIFIABLE_POLICY", None, None,
                f"state read {state_read.op_id} is not permitted: {sr_why}", "state_read_access")
        channel = "state"

    if channel is None:
        return DimensionResult(
            rule["id"], title, values, "UNIDENTIFIABLE_STRUCTURAL", None, None,
            "no observation channel declared by the rule is available", "observation_channel")

    # 3. cheapest budget
    bstar = steps + (policy.state_read_cost if channel == "state" else 0)
    probe = {
        "operation": op.op_id,
        "calls": steps,
        "repeat_identical": steps >= 2,
        "then_read": state_read.op_id if channel == "state" else None,
        "observe": channel,
        "estimated_calls": bstar,
    }

    if bstar > policy.max_calls:
        return DimensionResult(
            rule["id"], title, values, "BUDGET_LIMITED", channel, bstar,
            f"needs {bstar} calls but max_calls={policy.max_calls}", None, probe)

    return DimensionResult(rule["id"], title, values, "IDENTIFIABLE", channel, bstar,
                           f"separated by {bstar} call(s) via {channel}", None, probe)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyze(spec: dict, policy_data: dict, rules_doc: dict) -> dict:
    ops = iter_operations(spec)
    policy = Policy(policy_data)
    rules = rules_doc.get("dimensions") or []
    results = []
    price_of_safety = []

    for op in ops:
        state_read = find_state_read(op, ops) if op.is_write else None
        dims = []
        for rule in rules:
            if not rule_applies(rule, op):
                continue
            res = evaluate_rule(rule, op, state_read, policy)
            if res.status == "UNIDENTIFIABLE_POLICY":
                # would it be identifiable without the safety restrictions?
                loose = dict(policy_data)
                loose.update({
                    "forbid_repeat_identical_write": False,
                    "forbid_write_to_missing_resource": False,
                    "read_only": False,
                })
                rescued = evaluate_rule(rule, op, state_read, Policy(loose))
                if rescued.status in {"IDENTIFIABLE", "BUDGET_LIMITED"}:
                    price_of_safety.append({
                        "operation": op.op_id,
                        "dimension": rule["id"],
                        "without_policy": rescued.status,
                        "bstar_without_policy": rescued.bstar,
                        "reason": res.reason,
                    })
            dims.append(res)

        identifiable = [d for d in dims if d.status in {"IDENTIFIABLE", "BUDGET_LIMITED"}]
        total = 1
        for d in dims:
            total *= max(1, len(d.values))
        distinguishable = 1
        for d in identifiable:
            distinguishable *= max(1, len(d.values))

        results.append({
            "operation": op.op_id,
            "method": op.method,
            "path": op.path,
            "state_read": state_read.op_id if state_read else None,
            "dimensions": [d.to_dict() for d in dims],
            "total_contracts": total,
            "distinguishable_contracts": distinguishable,
            "coverage": round(distinguishable / total, 3) if total else 0.0,
        })

    flat = [d for r in results for d in r["dimensions"]]
    summary = {
        "operations": len(results),
        "dimensions_checked": len(flat),
        "identifiable": sum(d["status"] == "IDENTIFIABLE" for d in flat),
        "budget_limited": sum(d["status"] == "BUDGET_LIMITED" for d in flat),
        "unidentifiable_structural": sum(d["status"] == "UNIDENTIFIABLE_STRUCTURAL" for d in flat),
        "unidentifiable_policy": sum(d["status"] == "UNIDENTIFIABLE_POLICY" for d in flat),
        "price_of_safety": price_of_safety,
        "taxonomy": {
            "STRUCTURAL": sum(d["taxonomy"] == "STRUCTURAL" for d in flat),
            "SAFETY": sum(d["taxonomy"] == "SAFETY" for d in flat),
            "BUDGET": sum(d["taxonomy"] == "BUDGET" for d in flat),
        },
        "safe_identification_coverage": round(
            sum(d["status"] == "IDENTIFIABLE" for d in flat) / len(flat), 3) if flat else 0.0,
        "principle_coverage": round(
            sum(d["status"] in {"IDENTIFIABLE", "BUDGET_LIMITED"} for d in flat) / len(flat), 3
        ) if flat else 0.0,
        "assumptions": [
            "the API is treated as a black box; no calls are made",
            "contract semantics are limited to the dimensions in the rule catalog",
            "a state read is assumed to expose committed state",
            f"each state read costs {policy.state_read_cost} call(s)",
            "identifiability is relative to this rule catalog, policy and observation interface",
        ],
    }

    probe_plan = [
        {"operation": r["operation"],
         "probes": [{"dimension": d["dimension"], **d["probe"]}
                    for d in r["dimensions"]
                    if d["status"] == "IDENTIFIABLE" and d["probe"]]}
        for r in results
    ]
    probe_plan = [p for p in probe_plan if p["probes"]]

    return {
        "schema": "identifiability.report.v1",
        "spec_title": (spec.get("info") or {}).get("title"),
        "spec_version": (spec.get("info") or {}).get("version"),
        "policy": policy_data,
        "operations": results,
        "summary": summary,
        "probe_plan": probe_plan,
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
MARK = {
    "IDENTIFIABLE": "[ok]",
    "BUDGET_LIMITED": "[$$]",
    "UNIDENTIFIABLE_STRUCTURAL": "[xx]",
    "UNIDENTIFIABLE_POLICY": "[!!]",
}


def render_text(report: dict) -> str:
    s = report["summary"]
    lines = []
    lines.append(f"Contract Identifiability Report — {report.get('spec_title')}")
    lines.append(f"policy: max_calls={report['policy'].get('max_calls')}, "
                 f"repeat_write={'forbidden' if report['policy'].get('forbid_repeat_identical_write') else 'allowed'}, "
                 f"write_to_missing={'forbidden' if report['policy'].get('forbid_write_to_missing_resource') else 'allowed'}")
    lines.append("")
    for r in report["operations"]:
        lines.append(f"{r['operation']}")
        if r["state_read"]:
            lines.append(f"  state read: {r['state_read']}")
        lines.append(f"  distinguishable contracts: {r['distinguishable_contracts']}/{r['total_contracts']} "
                     f"({int(r['coverage'] * 100)}%)")
        for d in r["dimensions"]:
            mark = MARK.get(d["status"], "[??]")
            cost = f"B*={d['bstar']}" if d["bstar"] is not None else "B*=inf"
            lines.append(f"  {mark} {d['dimension']:<26} {cost:<8} {d['reason']}")
        lines.append("")

    lines.append("Summary")
    lines.append(f"  identifiable              : {s['identifiable']}")
    lines.append(f"  budget limited            : {s['budget_limited']}")
    lines.append(f"  unidentifiable (structure): {s['unidentifiable_structural']}")
    lines.append(f"  unidentifiable (policy)   : {s['unidentifiable_policy']}")
    lines.append(f"  safe identification cov.  : {s['safe_identification_coverage']:.1%} "
                 f"(in principle {s['principle_coverage']:.1%})")
    lines.append(f"  taxonomy                  : STRUCTURAL={s['taxonomy']['STRUCTURAL']} "
                 f"SAFETY={s['taxonomy']['SAFETY']} BUDGET={s['taxonomy']['BUDGET']}")
    if s["price_of_safety"]:
        lines.append("")
        lines.append("Price of safety (identifiable without the policy, never under it)")
        for p in s["price_of_safety"]:
            lines.append(f"  {p['operation']} :: {p['dimension']} "
                         f"(would need B*={p['bstar_without_policy']}) — {p['reason']}")
    lines.append("")
    lines.append("Assumptions")
    for a in s["assumptions"]:
        lines.append(f"  - {a}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static identifiability checker for tool contracts")
    ap.add_argument("--spec", required=True, help="OpenAPI 3.x JSON or YAML")
    ap.add_argument("--policy", help="safety policy JSON (defaults to the conservative policy)")
    ap.add_argument("--rules", default=str(__file__).replace("check.py", "rules/contract_dimensions.json"),
                    help="rule catalog JSON")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--out", help="write the report to this path")
    ap.add_argument("--fail-on-unidentifiable", action="store_true",
                    help="exit 2 when any difference is structurally/policy unidentifiable")
    args = ap.parse_args(argv)

    try:
        spec = load_spec(args.spec)
        policy = load_policy(args.policy)
        with open(args.rules, "r", encoding="utf-8") as fh:
            rules_doc = json.load(fh)
        report = analyze(spec, policy, rules_doc)
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover
        print(f"error: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    print(payload if args.json else render_text(report))

    s = report["summary"]
    if args.fail_on_unidentifiable and (s["unidentifiable_structural"] or s["unidentifiable_policy"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
