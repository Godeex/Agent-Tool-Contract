#!/usr/bin/env python3
"""P0 ablation: program-level actions WITHOUT an exact outcome predictor.

Same LLM selector and same (absent) filtering as the primitive baseline; only the
action unit changes from a primitive call to a probe program. The model never
sees candidate sets or predicted outcomes, and the final answer is the model's
own, as in the primitive baseline. This isolates action granularity from the
exact predictor used by CAP-LLM.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_pairwise_e1b import sample_tasks
from run_cap_set import programs, policy_allows, project_from, program_safe

ATTRS = pilot.ATTRS
VALS = pilot.VALUES

def feasible(iface, policy, budget, state):
    return [p for p in programs(iface) if policy_allows(p, policy) and len(p) <= budget
            and program_safe(state, p, policy)]

def choose(model, attr, feas, history, remaining):
    system = ("You choose probe programs for a black-box financial API whose documentation may be wrong. "
              f"Your goal is to determine the true value of `{attr}`; allowed values {list(VALS[attr])} or unknown. "
              "A program is a fixed sequence of calls and costs its number of calls. "
              'Reply with JSON: {"program": [...]} to probe, or {"stop": true} to answer now.')
    user = (f"Remaining budget: {remaining}. Feasible programs: {json.dumps([list(p) for p in feas])}.\n"
            f"History: {json.dumps(history)}")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        d, _ = pilot._chat(model, msgs)
        obj = json.loads((d.get("message") or {}).get("content") or "{}")
    except Exception:
        return None
    if obj.get("stop"):
        return "stop"
    p = obj.get("program")
    if not isinstance(p, list) or not p:
        return None
    try:
        return tuple(tuple(x) if isinstance(x, list) else x for x in p)
    except Exception:
        return None

def final_answer(model, attr, history):
    system = ("You diagnose a black-box financial API. Determine the true value of "
              f"`{attr}`; allowed values {list(VALS[attr])} or unknown. "
              'Reply with JSON: {"value": "<value or unknown>"}.')
    user = "History: " + json.dumps(history)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        d, _ = pilot._chat(model, msgs)
        v = json.loads((d.get("message") or {}).get("content") or "{}").get("value", "unknown")
    except Exception:
        v = "unknown"
    return v if v in VALS[attr] or v == "unknown" else "unknown"

def run(model, true, attr, iface, policy, budget):
    tstate = pilot.reset(); remaining = budget; history = []
    while remaining > 0:
        feas = feasible(iface, policy, remaining, tstate)
        if not feas:
            break
        p = choose(model, attr, feas, history, remaining)
        if p == "stop" or p is None:
            break
        if p not in [tuple(x) for x in feas]:
            p = tuple(min(feas, key=len))
        obs, tstate = project_from(p, true, tstate, iface)
        history.append({"program": [list(x) for x in p], "observations": list(obs)})
        remaining -= len(p)
    return final_answer(model, attr, history)

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    ident = {"n": 0, "ok": 0, "abst": 0}
    non = {"n": 0, "over": 0}
    per = {a: [0, 0] for a in ATTRS}
    for t in tasks:
        r, a = t["inst"], t["attr"]
        ans = run("qwen3:8b", r["true"], a, r["interface"], r["policy"], t["budget"])
        if r["oracle"][a] == "IDENTIFIABLE":
            ident["n"] += 1
            ident["ok"] += (ans == r["true"][a]); ident["abst"] += (ans == "unknown")
            per[a][1] += 1; per[a][0] += (ans == r["true"][a])
        else:
            non["n"] += 1; non["over"] += (ans != "unknown")
    out = {"accuracy": round(ident["ok"] / ident["n"], 4),
           "fnir": round(ident["abst"] / ident["n"], 4),
           "overclaim": round(non["over"] / non["n"], 4),
           "per_attr": {a: round(v[0] / v[1], 4) for a, v in per.items() if v[1]}}
    json.dump({"run": run_id, **out}, open(f"g1/runs/program_noexact_{run_id}.json", "w"), ensure_ascii=False, indent=2)
    print(run_id, out["accuracy"], out["fnir"], out["overclaim"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
