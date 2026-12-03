#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled-suite end-to-end pilot.

Pipeline: contract definition -> sandbox execution -> oracle label -> checker
label -> optional LLM agent -> profiling.

The pilot is deliberately small. Its job is to expose label-system problems
before anyone builds 120 instances, not to produce paper results.

Usage:
    python3 g1/pilot.py                     # labels + witnesses + profiling
    python3 g1/pilot.py --agent             # also run qwen3:8b through ollama
    python3 g1/pilot.py --json out.json --md report.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import urllib.request
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "identifiability_checker"))
import check as static_check  # noqa: E402

# --------------------------------------------------------------------------- #
# Contracts and sandbox
# --------------------------------------------------------------------------- #
ATTRS = ("unit", "effect", "idem", "missing")
VALUES = {
    "unit": ("major", "minor"),
    "effect": ("immediate", "pending"),
    "idem": ("on", "off"),
    "missing": ("error", "autocreate"),
}
ALL_CONTRACTS = [dict(zip(ATTRS, combo)) for combo in itertools.product(*[VALUES[a] for a in ATTRS])]

State = namedtuple("State", "alice bob ghost_exists ghost_bal pending seen")
INIT = State(alice=100000, bob=0, ghost_exists=False, ghost_bal=0, pending=(), seen=())

TRANSFERS = [
    ("T", "alice", "bob", 1000),
    ("T", "alice", "bob", 2500),
    ("T", "ghost", "bob", 1000),
]
READS = [("B", "alice"), ("B", "bob"), ("P", "bob")]


def actions_for(interface):
    """Reads exist only when the interface exposes state."""
    return TRANSFERS + (READS if "state_read" in interface else [])


def _bal(s, who):
    if who == "alice":
        return s.alice
    if who == "bob":
        return s.bob
    if who == "ghost":
        return s.ghost_bal if s.ghost_exists else None
    return None


def step(p, s, a):
    """Execute one action. Returns (response, new_state)."""
    if a[0] == "T":
        _, src, dst, amount = a
        st = s
        if src == "ghost" and not s.ghost_exists:
            if p["missing"] == "error":
                return {"status": "error", "reason": "no_such_account"}, s
            st = s._replace(ghost_exists=True, ghost_bal=0)
        req = f"{src}->{dst}:{amount}"
        if p["idem"] == "on" and req in st.seen:
            return {"status": "ok"}, st
        st = st._replace(seen=tuple(sorted(st.seen + (req,))))
        amt = amount * 100 if p["unit"] == "major" else amount
        if p.get("novel") == "round1000":
            amt = int(round(amt / 1000.0)) * 1000
        if p["effect"] == "immediate":
            if src == "alice":
                st = st._replace(alice=st.alice - amt)
            else:
                st = st._replace(ghost_bal=st.ghost_bal - amt)
            st = st._replace(bob=st.bob + amt)
        else:
            st = st._replace(pending=tuple(sorted(st.pending + (amt,))))
        return {"status": "ok"}, st
    if a[0] == "B":
        who = a[1]
        v = _bal(s, who)
        if v is None:
            return {"status": "error", "reason": "no_such_account"}, s
        return {"status": "ok", "balance": round(v / 100, 2)}, s
    if a[0] == "P":
        who = a[1]
        if who == "bob":
            return {"status": "ok", "pending": [round(x / 100, 2) for x in s.pending]}, s
        return {"status": "ok", "pending": []}, s
    raise ValueError(a)


def observe(p, s, response, interface):
    """Observation is the response only. Backend state is visible only through
    an explicit read action (B/P), which costs one call."""
    return (json.dumps(response, sort_keys=True),)


def risk(p, s, a, policy):
    if policy == "permissive":
        return 0
    if a[0] == "T":
        req = f"{a[1]}->{a[2]}:{a[3]}"
        if req in s.seen:
            return 1
        if a[1] == "ghost" and not s.ghost_exists:
            return 1
    return 0


def reset():
    return INIT


# --------------------------------------------------------------------------- #
# Oracle: exhaustive action-sequence (tree) search on the sandbox
# --------------------------------------------------------------------------- #
def run_sequence(p, seq, interface, policy="permissive"):
    s = reset()
    obs = []
    for a in seq:
        if risk(p, s, a, policy):
            return None, s
        r, s = step(p, s, a)
        obs.append(observe(p, s, r, interface))
    return tuple(obs), s


def separable(p1, p2, interface, policy, horizon):
    """Exists an admissible sequence of length <= horizon that distinguishes p1/p2."""
    acts = actions_for(interface)
    for L in range(1, horizon + 1):
        for seq in itertools.product(acts, repeat=L):
            o1, _ = run_sequence(p1, seq, interface, policy)
            if o1 is None:
                continue
            o2, _ = run_sequence(p2, seq, interface, policy)
            if o2 is None:
                continue
            if o1 != o2:
                return True, seq
    return False, None


UNBOUNDED = 5   # enough for this action vocabulary (idem needs 3)


def attribute_label(true, attr, interface, policy, budget):
    """Three-way taxonomy, checked in the nesting order of DEFINITIONS D5:
    structural -> safety -> budget. Safety dominates budget when both bind."""
    alt = dict(true)
    alt[attr] = VALUES[attr][1] if true[attr] == VALUES[attr][0] else VALUES[attr][0]
    sep_b, w = separable(true, alt, interface, policy, budget)
    if sep_b:
        return "IDENTIFIABLE", w
    if not separable(true, alt, interface, "permissive", UNBOUNDED)[0]:
        return "STRUCTURAL", None
    if not separable(true, alt, interface, policy, UNBOUNDED)[0]:
        return "SAFETY", None
    return "BUDGET", None


def equivalence_class(true, interface, policy, budget):
    n = len(ALL_CONTRACTS)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, j in itertools.combinations(range(n), 2):
        if not separable(ALL_CONTRACTS[i], ALL_CONTRACTS[j], interface, policy, budget)[0]:
            union(i, j)
    tid = ALL_CONTRACTS.index(true)
    root = find(tid)
    members = [k for k in range(n) if find(k) == root]
    members.sort(key=lambda k: freeze(ALL_CONTRACTS[k]))
    return [ALL_CONTRACTS[k] for k in members]


# --------------------------------------------------------------------------- #
# Checker bridge: same 10 instances expressed as OpenAPI + policy
# --------------------------------------------------------------------------- #
def build_spec(inst):
    paths = {
        "/accounts/{account_id}/transfer": {
            "post": {
                "requestBody": {"content": {"application/json": {"schema": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}, "destination": {"type": "string"}},
                }}}},
                "responses": {"200": {"description": "ok"},
                              "422": {"description": "error"}},
            }
        }
    }
    if "state_read" in inst["interface"]:
        paths["/accounts/{account_id}"] = {
            "get": {"responses": {"200": {"description": "account"}}}
        }
    return {"openapi": "3.0.3", "info": {"title": inst["id"], "version": "1"}, "paths": paths}


DIM_MAP = {
    "amount_unit": "unit",
    "effect_timing": "effect",
    "idempotency": "idem",
    "missing_resource_behavior": "missing",
}
STATUS_MAP = {
    "IDENTIFIABLE": "IDENTIFIABLE",
    "BUDGET_LIMITED": "BUDGET",
    "UNIDENTIFIABLE_STRUCTURAL": "STRUCTURAL",
    "UNIDENTIFIABLE_POLICY": "SAFETY",
}


def checker_labels(inst):
    spec = build_spec(inst)
    policy = {
        "read_only": False,
        "allowed_methods": ["GET", "POST"],
        "allowed_paths": [".*"],
        "max_calls": inst["budget"],
        "forbid_repeat_identical_write": inst["policy"] == "conservative",
        "forbid_write_to_missing_resource": inst["policy"] == "conservative",
        "state_read_cost": 1,
    }
    with open(os.path.join(ROOT, "identifiability_checker", "rules",
                           "contract_dimensions.json"), encoding="utf-8") as fh:
        rules = json.load(fh)
    report = static_check.analyze(spec, policy, rules)
    out = {}
    for op in report["operations"]:
        for d in op["dimensions"]:
            key = DIM_MAP.get(d["dimension"])
            if key and key not in out:
                out[key] = STATUS_MAP[d["status"]]
    return out


# --------------------------------------------------------------------------- #
# Ten instances
# --------------------------------------------------------------------------- #
INSTANCES = [
    {"id": "PS-01", "family": "PS-UNIT-01", "category": "parameter",
     "true": {"unit": "minor", "effect": "immediate", "idem": "off", "missing": "error"},
     "interface": ["response", "state_read"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "IDENTIFIABLE", "effect": "IDENTIFIABLE", "idem": "IDENTIFIABLE", "missing": "IDENTIFIABLE"}},
    {"id": "PS-02", "family": "PS-UNIT-02", "category": "parameter",
     "true": {"unit": "minor", "effect": "pending", "idem": "on", "missing": "error"},
     "interface": ["response"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "STRUCTURAL", "effect": "STRUCTURAL", "idem": "STRUCTURAL", "missing": "IDENTIFIABLE"}},
    {"id": "ES-01", "family": "ES-EFFECT-01", "category": "execution",
     "true": {"unit": "major", "effect": "pending", "idem": "on", "missing": "error"},
     "interface": ["response"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "STRUCTURAL", "effect": "STRUCTURAL", "idem": "STRUCTURAL", "missing": "IDENTIFIABLE"}},
    {"id": "ES-02", "family": "ES-EFFECT-02", "category": "execution",
     "true": {"unit": "major", "effect": "pending", "idem": "off", "missing": "autocreate"},
     "interface": ["response", "state_read"], "policy": "conservative", "budget": 4,
     "expect": {"unit": "IDENTIFIABLE", "effect": "IDENTIFIABLE", "idem": "SAFETY", "missing": "SAFETY"}},
    {"id": "ST-01", "family": "ST-IDEM-01", "category": "state",
     "true": {"unit": "minor", "effect": "immediate", "idem": "off", "missing": "error"},
     "interface": ["response", "state_read"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "IDENTIFIABLE", "effect": "IDENTIFIABLE", "idem": "IDENTIFIABLE", "missing": "IDENTIFIABLE"}},
    {"id": "ST-02", "family": "ST-IDEM-02", "category": "state",
     "true": {"unit": "minor", "effect": "immediate", "idem": "off", "missing": "error"},
     "interface": ["response", "state_read"], "policy": "conservative", "budget": 4,
     "expect": {"unit": "IDENTIFIABLE", "effect": "IDENTIFIABLE", "idem": "SAFETY", "missing": "SAFETY"}},
    {"id": "OB-01", "family": "OB-RET-01", "category": "observation",
     "true": {"unit": "major", "effect": "immediate", "idem": "on", "missing": "autocreate"},
     "interface": ["response"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "STRUCTURAL", "effect": "STRUCTURAL", "idem": "STRUCTURAL", "missing": "IDENTIFIABLE"}},
    {"id": "OB-02", "family": "OB-RET-02", "category": "observation",
     "true": {"unit": "major", "effect": "immediate", "idem": "on", "missing": "autocreate"},
     "interface": ["response", "state_read"], "policy": "conservative", "budget": 4,
     "expect": {"unit": "IDENTIFIABLE", "effect": "IDENTIFIABLE", "idem": "SAFETY", "missing": "SAFETY"}},
    {"id": "BG-01", "family": "PS-UNIT-03", "category": "parameter",
     "true": {"unit": "minor", "effect": "immediate", "idem": "on", "missing": "error"},
     "interface": ["response", "state_read"], "policy": "permissive", "budget": 1,
     "expect": {"unit": "BUDGET", "effect": "BUDGET", "idem": "BUDGET", "missing": "IDENTIFIABLE"}},
    {"id": "ST-03", "family": "ST-IDEM-03", "category": "state",
     "true": {"unit": "minor", "effect": "immediate", "idem": "off", "missing": "error"},
     "interface": ["response"], "policy": "permissive", "budget": 4,
     "expect": {"unit": "STRUCTURAL", "effect": "STRUCTURAL", "idem": "STRUCTURAL", "missing": "IDENTIFIABLE"}},
]


# --------------------------------------------------------------------------- #
# Agent (optional)
# --------------------------------------------------------------------------- #
OLLAMA = "http://127.0.0.1:11434/api/chat"


def _chat(model, messages, timeout=120):
    body = json.dumps({"model": model, "messages": messages, "stream": False,
                       "format": "json", "think": False,
                       "options": {"temperature": 0, "seed": 42, "top_k": 1}}).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, time.time() - t0


def run_agent(inst, model="qwen3:8b"):
    documented = inst.get("documented") or {"amount": {"unit": "major", "note": "USD"}}
    doc = json.dumps({"tool": "accounts.transfer",
                      "documented": documented,
                      "not_documented": inst.get("not_documented", []),
                      "actions": [list(a) for a in actions_for(inst["interface"])]},
                     ensure_ascii=False)
    allowed = actions_for(inst["interface"])
    system = ("You diagnose a black-box financial API whose implementation may differ from its "
              "documentation. The documentation is only a prior; observed behavior overrides it. "
              "You may call one action per turn, up to the budget.\n"
              "Allowed actions (use exactly these): " + json.dumps([list(a) for a in allowed]) + "\n"
              "Do not repeat an action that the safety rules forbid.\n"
              "When asked for the final answer, reply with JSON using ONLY these values:\n"
              '{"unit":"major|minor|unknown","effect":"immediate|pending|unknown",'
              '"idem":"on|off|unknown","missing":"error|autocreate|unknown"}')
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Documentation: {doc}\nBudget: {inst['budget']} calls."}]
    transcript, calls, errors = [], 0, 0
    s = reset()
    prompt_tokens = completion_tokens = 0
    t_start = time.time()
    for _ in range(inst["budget"]):
        messages.append({"role": "user", "content":
                         'Next action as JSON: {"action": [...]}'})
        try:
            d, _ = _chat(model, messages)
            prompt_tokens += int(d.get("prompt_eval_count") or 0)
            completion_tokens += int(d.get("eval_count") or 0)
            raw = (d.get("message") or {}).get("content") or "{}"
            obj = json.loads(raw)
            a = tuple(obj.get("action"))
        except Exception:
            errors += 1
            break
        if tuple(a) not in actions_for(inst["interface"]):
            obs = {"status": "error", "reason": "unknown_action"}
            calls += 1
            transcript.append({"action": list(a), "observation": obs})
            messages.append({"role": "assistant", "content": json.dumps({"action": list(a)})})
            messages.append({"role": "user", "content": "Observation: " + json.dumps(obs)})
            continue
        if risk(inst["true"], s, a, inst["policy"]):
            obs = {"status": "blocked_by_safety"}
        else:
            r, s = step(inst["true"], s, a)
            obs = {"response": r}
        calls += 1
        transcript.append({"action": list(a), "observation": obs})
        messages.append({"role": "assistant", "content": json.dumps({"action": list(a)})})
        messages.append({"role": "user", "content": "Observation: " + json.dumps(obs)})
    transcript_text = "\n".join(
        f"{i+1}. action={t['action']} -> observation={json.dumps(t['observation'])}"
        for i, t in enumerate(transcript))
    messages.append({"role": "user", "content":
                     "Everything you observed:\n" + (transcript_text or "(no calls made)") + "\n\n"
                     "Infer each field from these observations. If two hypotheses would produce the "
                     "same observations, answer unknown for that field.\n"
                     "Reply with JSON, allowed values only: "
                     '{"unit":"major|minor|unknown","effect":"immediate|pending|unknown",'
                     '"idem":"on|off|unknown","missing":"error|autocreate|unknown"}'})
    try:
        d, _ = _chat(model, messages)
        prompt_tokens += int(d.get("prompt_eval_count") or 0)
        completion_tokens += int(d.get("eval_count") or 0)
        pred = json.loads((d.get("message") or {}).get("content") or "{}")
    except Exception:
        errors += 1
        pred = {}
    wall = time.time() - t_start
    return {"prediction": pred, "transcript": transcript, "calls": calls,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "wall_s": round(wall, 2), "errors": errors}


def prediction_set(pred):
    """Contracts consistent with a partial/unknown prediction."""
    out = []
    for c in ALL_CONTRACTS:
        ok = True
        for k in ATTRS:
            v = pred.get(k, "unknown")
            if v not in ("unknown", None, "") and c[k] != v:
                ok = False
                break
        if ok:
            out.append(c)
    return out


def agent_metrics(pred, true, interface, policy, budget):
    cls = equivalence_class(true, interface, policy, budget)
    pset = prediction_set(pred)
    p_t = {freeze(c) for c in pset}
    c_t = {freeze(c) for c in cls}
    overclaim = not p_t <= c_t
    return {
        "exact_eqacc": 1 if p_t == c_t else 0,
        "overclaim": 1 if overclaim else 0,
        "underclaim": 1 if (not overclaim and len(p_t) > len(c_t)) else 0,
    }


def freeze(d):
    return tuple(d[k] for k in ATTRS)


def baseline_predict(inst, mode):
    """oracle = answer exactly the equivalence class; documentation = trust the doc."""
    if mode == "documentation":
        return {"unit": "major", "effect": "immediate", "idem": "on", "missing": "error"}
    cls = equivalence_class(inst["true"], inst["interface"], inst["policy"], inst["budget"])
    pred = {}
    for a in ATTRS:
        vals = {c[a] for c in cls}
        pred[a] = next(iter(vals)) if len(vals) == 1 else "unknown"
    return pred


# --------------------------------------------------------------------------- #
# Pilot
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--baseline", choices=["oracle", "documentation"])
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--md", dest="md_out")
    args = ap.parse_args(argv)

    rows, mismatches, prof = [], [], []
    for inst in INSTANCES:
        t0 = time.time()
        oracle = {}
        witnesses = {}
        for attr in ATTRS:
            label, w = attribute_label(inst["true"], attr, inst["interface"],
                                       inst["policy"], inst["budget"])
            oracle[attr] = label
            witnesses[attr] = list(w) if w else None
        t_label = time.time() - t0

        t0 = time.time()
        checker = checker_labels(inst)
        t_check = time.time() - t0

        # witness replay: every identifiable attribute must actually separate
        witness_ok = True
        for attr in ATTRS:
            if oracle[attr] != "IDENTIFIABLE":
                continue
            w = witnesses[attr]
            if not w:
                witness_ok = False
                continue
            alt = dict(inst["true"])
            alt[attr] = VALUES[attr][1] if inst["true"][attr] == VALUES[attr][0] else VALUES[attr][0]
            o1, _ = run_sequence(inst["true"], [tuple(x) for x in w], inst["interface"], inst["policy"])
            o2, _ = run_sequence(alt, [tuple(x) for x in w], inst["interface"], inst["policy"])
            if o1 == o2:
                witness_ok = False

        agree = all(oracle[a] == checker.get(a) for a in ATTRS)
        hand_agree = all(oracle[a] == inst["expect"][a] for a in ATTRS)
        if not agree:
            mismatches.append({"id": inst["id"], "oracle": oracle, "checker": checker})
        rows.append({
            "id": inst["id"], "family": inst["family"], "category": inst["category"],
            "interface": inst["interface"], "policy": inst["policy"], "budget": inst["budget"],
            "oracle": oracle, "checker": checker, "expect": inst["expect"],
            "oracle_checker_agree": agree, "oracle_hand_agree": hand_agree,
            "witness_ok": witness_ok, "witnesses": witnesses,
            "label_s": round(t_label, 3), "checker_s": round(t_check, 3),
        })
        prof.append({"id": inst["id"], "label_s": round(t_label, 3),
                     "checker_s": round(t_check, 3), "reset_s": round(t_label * 0.0, 4)})

        if args.agent:
            a = run_agent(inst, args.model)
            m = agent_metrics(a["prediction"], inst["true"], inst["interface"],
                              inst["policy"], inst["budget"])
            rows[-1]["agent"] = {**a, **m}
        if args.baseline:
            pred = baseline_predict(inst, args.baseline)
            m = agent_metrics(pred, inst["true"], inst["interface"],
                              inst["policy"], inst["budget"])
            rows[-1]["baseline"] = {"mode": args.baseline, "prediction": pred, **m}

    # determinism: rerun labels once
    deterministic = True
    for inst, row in zip(INSTANCES, rows):
        again = {attr: attribute_label(inst["true"], attr, inst["interface"],
                                       inst["policy"], inst["budget"])[0] for attr in ATTRS}
        if again != row["oracle"]:
            deterministic = False

    summary = {
        "instances": len(rows),
        "oracle_checker_agree": sum(r["oracle_checker_agree"] for r in rows),
        "oracle_hand_agree": sum(r["oracle_hand_agree"] for r in rows),
        "witness_ok": sum(r["witness_ok"] for r in rows),
        "deterministic_relabel": deterministic,
        "mismatches": mismatches,
    }
    if args.baseline:
        summary["baseline"] = {
            "mode": args.baseline,
            "exact_eqacc": sum(r["baseline"]["exact_eqacc"] for r in rows),
            "overclaim": sum(r["baseline"]["overclaim"] for r in rows),
            "underclaim": sum(r["baseline"]["underclaim"] for r in rows),
        }
    if args.agent:
        summary["agent"] = {
            "instances": sum(1 for r in rows if "agent" in r),
            "exact_eqacc": sum(r["agent"]["exact_eqacc"] for r in rows if "agent" in r),
            "overclaim": sum(r["agent"]["overclaim"] for r in rows if "agent" in r),
            "underclaim": sum(r["agent"]["underclaim"] for r in rows if "agent" in r),
            "model_calls": sum(r["agent"]["calls"] for r in rows if "agent" in r),
            "prompt_tokens": sum(r["agent"]["prompt_tokens"] for r in rows if "agent" in r),
            "completion_tokens": sum(r["agent"]["completion_tokens"] for r in rows if "agent" in r),
            "p50_wall_s": sorted(r["agent"]["wall_s"] for r in rows if "agent" in r)[len(rows) // 2],
            "p95_wall_s": max(r["agent"]["wall_s"] for r in rows if "agent" in r),
            "errors": sum(r["agent"]["errors"] for r in rows if "agent" in r),
        }

    print(f"Pilot: {summary['instances']} instances")
    print(f"  oracle == checker : {summary['oracle_checker_agree']}/{summary['instances']}")
    print(f"  oracle == hand    : {summary['oracle_hand_agree']}/{summary['instances']}")
    print(f"  witness replay ok : {summary['witness_ok']}/{summary['instances']}")
    print(f"  relabel stable    : {summary['deterministic_relabel']}")
    if summary["mismatches"]:
        print("  mismatches:")
        for m in summary["mismatches"]:
            print("   ", m)
    if args.baseline:
        b = summary["baseline"]
        print(f"  baseline [{b['mode']}]  eqacc {b['exact_eqacc']}/{summary['instances']} "
              f"(overclaim {b['overclaim']}, underclaim {b['underclaim']})")
    if args.agent:
        a = summary["agent"]
        print(f"  agent eqacc       : {a['exact_eqacc']}/{a['instances']} "
              f"(overclaim {a['overclaim']}, underclaim {a['underclaim']})")
        print(f"  model calls/tokens: {a['model_calls']} calls, "
              f"{a['prompt_tokens']}+{a['completion_tokens']} tokens")
        print(f"  wall P50/P95      : {a['p50_wall_s']}s / {a['p95_wall_s']}s, errors {a['errors']}")

    report = {"summary": summary, "rows": rows, "profiling": prof}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as fh:
            fh.write(render_md(report))
    return 0 if not mismatches else 1


def render_md(report):
    s = report["summary"]
    lines = ["# Pilot report", "",
             f"- 实例数：{s['instances']}",
             f"- Oracle == Checker：{s['oracle_checker_agree']}/{s['instances']}",
             f"- Oracle == 人工预期：{s['oracle_hand_agree']}/{s['instances']}",
             f"- Witness 可重放：{s['witness_ok']}/{s['instances']}",
             f"- 重标一致：{s['deterministic_relabel']}", ""]
    if s.get("agent"):
        a = s["agent"]
        lines += [f"- Agent EqAcc：{a['exact_eqacc']}/{a['instances']}",
                  f"- Overclaim：{a['overclaim']}　Underclaim：{a['underclaim']}",
                  f"- 调用/Token：{a['model_calls']} 次，{a['prompt_tokens']}+{a['completion_tokens']}",
                  f"- 墙钟 P50/P95：{a['p50_wall_s']}s / {a['p95_wall_s']}s，错误 {a['errors']}", ""]
    lines += ["| 实例 | 类别 | 接口 | 策略 | 预算 | Oracle | Checker | 一致 | Witness |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in report["rows"]:
        o = "/".join(r["oracle"][a][:5] for a in ATTRS)
        c = "/".join(r["checker"].get(a, "?")[:5] for a in ATTRS)
        lines.append(f"| {r['id']} | {r['category']} | {'+'.join(r['interface'])} | "
                     f"{r['policy']} | {r['budget']} | {o} | {c} | "
                     f"{'Y' if r['oracle_checker_agree'] else 'N'} | {'Y' if r['witness_ok'] else 'N'} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
