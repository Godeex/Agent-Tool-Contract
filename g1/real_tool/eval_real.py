#!/usr/bin/env python3
"""External-validity check on a real SQLite ledger.

The environment is a real SQLite 3.45 database.  The hidden contract is a
schema/trigger configuration enforced by the database (foreign keys, UNIQUE
constraint, triggers).  Labels are computed by exhaustive execution of safe
sequences against the database, not by the Python simulator used in the main
suite.  Primitive and CAP-LLM agents then interact with the same database.
"""
from __future__ import annotations

import itertools, json, sys
sys.path.insert(0, "g1")
import pilot
from real_tool.sqlite_tool import Tool, ALL_CONTRACTS, ATTRS, VALUES, actions_for, freeze

PROGRAMS = [
    [("T", "alice", "bob", 1000)],
    [("T", "ghost", "bob", 1000)],
    [("T", "alice", "bob", 1000), ("B", "alice")],
    [("T", "alice", "bob", 1000), ("P", "bob")],
    [("T", "alice", "bob", 1000), ("T", "alice", "bob", 1000), ("B", "alice")],
    [("T", "alice", "bob", 1000), ("T", "alice", "bob", 1000), ("P", "bob")],
    [("T", "ghost", "bob", 1000), ("B", "alice")],
]

def safe_static(prog, policy):
    if policy != "conservative":
        return True
    if any(a[0] == "T" and a[1] == "ghost" for a in prog):
        return False
    if sum(1 for a in prog if a == ("T", "alice", "bob", 1000)) >= 2:
        return False
    return True

def program_safe(tool, prog, policy):
    t = tool.clone()
    for a in prog:
        if not safe_step(t, a, policy):
            return False
        t.step(a)
    return True

def feasible(iface, policy, rem, tools):
    acts = actions_for(iface)
    out = []
    for p in PROGRAMS:
        if len(p) <= rem and all(a in acts for a in p) and safe_static(p, policy) \
           and all(program_safe(t, p, policy) for t in tools):
            out.append(tuple(p))
    return sorted(set(out), key=len)

def safe_step(tool, action, policy):
    if policy != "conservative" or action[0] != "T":
        return True
    if action[1] == "ghost":
        return False
    rid = f"{action[1]}->{action[2]}:{action[3]}"
    return tool.conn.execute("SELECT 1 FROM ledger WHERE req_id=?", (rid,)).fetchone() is None

def separable(a, b, iface, policy, horizon):
    acts = actions_for(iface)
    for L in range(1, horizon + 1):
        for seq in itertools.product(acts, repeat=L):
            ta, tb = Tool(a), Tool(b)
            oa, ob, ok = [], [], True
            for act in seq:
                if not safe_step(ta, act, policy) or not safe_step(tb, act, policy):
                    ok = False; break
                ra, rb = ta.step(act), tb.step(act)
                oa.append(ta.observe(act, ra)); ob.append(tb.observe(act, rb))
            if ok and oa != ob:
                return True, seq
    return False, None

def classify(true, attr, iface, policy, budget):
    alt = dict(true); alt[attr] = VALUES[attr][1] if true[attr] == VALUES[attr][0] else VALUES[attr][0]
    sep, witness = separable(true, alt, iface, policy, budget)
    if sep:
        return "IDENTIFIABLE", witness, alt
    if not separable(true, alt, iface, "permissive", 4)[0]:
        return "STRUCTURAL", None, alt
    if not separable(true, alt, iface, policy, 4)[0]:
        return "SAFETY", None, alt
    return "BUDGET", None, alt

BASE = dict(unit="major", effect="immediate", idem="on", missing="error")
BASE_B = dict(unit="minor", effect="pending", idem="off", missing="autocreate")

TASKS = [
    ("unit", BASE, "response+state", "permissive", 2),
    ("effect", BASE, "response+state", "permissive", 2),
    ("idem", BASE, "response+state", "permissive", 3),
    ("missing", BASE, "response", "permissive", 1),
    ("unit", BASE, "response", "permissive", 2),
    ("idem", BASE, "response+state", "conservative", 3),
    ("missing", BASE, "response", "conservative", 1),
    ("idem", BASE, "response+state", "permissive", 2),
    ("unit", BASE_B, "response+state", "permissive", 2),
    ("effect", BASE_B, "response+state", "permissive", 2),
    ("idem", BASE_B, "response+state", "permissive", 3),
    ("missing", BASE_B, "response", "permissive", 1),
    ("effect", BASE_B, "response", "permissive", 2),
    ("idem", BASE_B, "response+state", "conservative", 3),
    ("missing", BASE_B, "response", "conservative", 1),
    ("idem", BASE_B, "response+state", "permissive", 2),
]

def build_tasks():
    tasks = []
    for i, (attr, base, iface, policy, budget) in enumerate(TASKS):
        label, witness, alt = classify(base, attr, iface, policy, budget)
        t = dict(task_id=f"real-{i}", attr=attr, true=base, alt=alt, interface=iface,
                 policy=policy, budget=budget, label=label,
                 witness=[list(x) for x in witness] if witness else None)
        t["target"] = base[attr]
        tasks.append(t)
    return tasks

def llm_action(model, attr, allowed, history, remaining):
    system = ("You diagnose a black-box ledger API backed by SQLite. Its documentation may be wrong. "
              f"Determine the true value of `{attr}`; allowed values {list(VALUES[attr])} or unknown. "
              "Each action costs one call. Actions are JSON arrays: "
              '["T", source, destination, amount], ["B", account], or ["P", account]. '
              'Reply with JSON {"action": [...]} to probe or {"stop": true} to answer now.')
    user = f"Remaining budget: {remaining}. Allowed actions: {json.dumps([list(a) for a in allowed])}.\nHistory: {json.dumps(history)}"
    try:
        d, _ = pilot._chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}])
        obj = json.loads((d.get("message") or {}).get("content") or "{}")
    except Exception:
        return None
    if obj.get("stop"):
        return "stop"
    a = obj.get("action")
    return tuple(a) if isinstance(a, list) and a else None

def llm_program(model, attr, feas, history, remaining):
    system = ("You choose probe programs for a black-box ledger API backed by SQLite. "
              f"Determine the true value of `{attr}`; allowed values {list(VALUES[attr])} or unknown. "
              "A program is a fixed sequence of calls and costs its length. "
              'Reply with JSON {"program": [[...], ...]}.')
    user = f"Remaining budget: {remaining}. Feasible programs: {json.dumps([list(map(list, p)) for p in feas])}.\nHistory: {json.dumps(history)}"
    try:
        d, _ = pilot._chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}])
        obj = json.loads((d.get("message") or {}).get("content") or "{}")
        p = obj.get("program")
        return tuple(tuple(a) for a in p) if isinstance(p, list) and p else None
    except Exception:
        return None

def llm_answer(model, attr, history):
    system = ("You diagnose a black-box ledger API. Determine the true value of "
              f"`{attr}`; allowed values {list(VALUES[attr])} or unknown. "
              'Reply with JSON {"value": "<value or unknown>"}.')
    try:
        d, _ = pilot._chat(model, [{"role": "system", "content": system},
                                   {"role": "user", "content": "History: " + json.dumps(history)}])
        v = json.loads((d.get("message") or {}).get("content") or "{}").get("value", "unknown")
    except Exception:
        v = "unknown"
    return v if v in VALUES[attr] or v == "unknown" else "unknown"

def primitive(task, model):
    tool = Tool(task["true"]); rem = task["budget"]; hist = []
    acts = actions_for(task["interface"])
    while rem > 0:
        a = llm_action(model, task["attr"], acts, hist, rem)
        if a == "stop" or a is None:
            break
        if a not in acts or not safe_step(tool, a, task["policy"]):
            a = next((x for x in acts if safe_step(tool, x, task["policy"])), None)
            if a is None:
                break
        r = tool.step(a); hist.append({"action": list(a), "response": r}); rem -= 1
    return llm_answer(model, task["attr"], hist)

def cap(task, model):
    H = {freeze(c): Tool(c) for c in ALL_CONTRACTS}
    true_tool = Tool(task["true"]); rem = task["budget"]; hist = []
    while rem > 0 and len(H) > 1:
        feas = feasible(task["interface"], task["policy"], rem, list(H.values()))
        if not feas:
            break
        p = llm_program(model, task["attr"], feas, hist, rem)
        if p not in feas:
            p = feas[0]
        actual = true_tool.run(p)
        newH = {}
        for k, t in H.items():
            clone = t.clone(); pred = clone.run(p)
            if pred == actual:
                newH[k] = clone
        H = newH
        rem -= len(p)
        hist.append({"program": [list(a) for a in p], "observation": list(actual)})
        vals = {t.c[task["attr"]] for t in H.values()}
        if len(vals) == 1:
            return next(iter(vals))
    vals = {t.c[task["attr"]] for t in H.values()}
    return next(iter(vals)) if len(vals) == 1 else "unknown"

def evaluate(model, seed_note=""):
    tasks = build_tasks()
    out = {"model": model, "note": seed_note, "tasks": [], "per_attr": {}}
    for t in tasks:
        pa = primitive(t, model); ca = cap(t, model)
        out["tasks"].append({"task_id": t["task_id"], "attr": t["attr"], "label": t["label"],
                             "target": t["target"], "primitive": pa, "cap": ca})
    for m in ("primitive", "cap"):
        idn = [x for x in out["tasks"] if x["label"] == "IDENTIFIABLE"]
        non = [x for x in out["tasks"] if x["label"] != "IDENTIFIABLE"]
        out[m] = {"acc": round(sum(x[m] == x["target"] for x in idn) / len(idn), 4),
                  "fnir": round(sum(x[m] == "unknown" for x in idn) / len(idn), 4),
                  "overclaim": round(sum(x[m] != "unknown" for x in non) / len(non), 4),
                  "n_id": len(idn), "n_non": len(non)}
    return out

if __name__ == "__main__":
    if "--labels" in sys.argv:
        print(json.dumps(build_tasks(), indent=2))
    else:
        run = sys.argv[1] if len(sys.argv) > 1 else "1"
        model = sys.argv[2] if len(sys.argv) > 2 else "qwen3:8b"
        out = evaluate(model, run)
        tag = model.replace(":", "").replace(".", "")
        json.dump(out, open(f"g1/runs/real_tool_{tag}_{run}.json", "w"), indent=2)
        print(model, run, out["primitive"], out["cap"], flush=True)
