#!/usr/bin/env python3
"""CAP-LLM: the model selects probe programs; the mechanism executes, filters
the candidate set with the hypothesis semantics, and answers when candidates
agree. This isolates program-selection quality from answer calibration.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_cap_set import programs, policy_allows, project_from, pset, flip, program_safe, has_repeat

ATTRS = pilot.ATTRS
VALS = pilot.VALUES

def feasible_programs(iface, policy, budget, states, drop_repeat=False):
    progs = [p for p in programs(iface) if not (drop_repeat and has_repeat(p))]
    return [list(p) for p in progs
            if policy_allows(p, policy) and len(p) <= budget
            and all(program_safe(st, p, policy) for st in states)]

def choose_program(model, attr, inst, feas, history, remaining):
    system = ("You choose probe programs for a black-box financial API. Documentation may be wrong. "
              f"Your only goal: determine the true value of `{attr}`; allowed values {list(VALS[attr])} or unknown. "
              "A program is a list of calls; its cost is the number of calls. "
              "Choose the program most likely to reveal the target attribute within the remaining budget. "
              'Reply with JSON: {"program": [...]} .')
    user = (f"Remaining budget: {remaining}. Feasible programs: {json.dumps(feas)}.\n"
            f"History: {json.dumps(history)}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        d, _ = pilot._chat(model, messages)
        obj = json.loads((d.get("message") or {}).get("content") or "{}")
        p = obj.get("program")
        if not isinstance(p, list) or not p:
            return None
        try:
            return tuple(tuple(x) if isinstance(x, list) else x for x in p)
        except Exception:
            return None
    except Exception:
        return None

def run(model, true, attr, iface, policy, budget, drop_repeat=False, predictor="point"):
    H = {pilot.freeze(c): c for c in pilot.ALL_CONTRACTS}
    states = {k: pilot.reset() for k in H}
    tstate = pilot.reset()
    remaining = budget
    history = []
    while remaining > 0 and len(H) > 1:
        feas = feasible_programs(iface, policy, remaining, states.values(), drop_repeat)
        if not feas:
            break
        p = choose_program(model, attr, None, feas, history, remaining)
        if p is None or p not in [tuple(x) for x in feas]:
            p = tuple(min(feas, key=len))      # fallback, counted as a choice error
        obs, tstate = project_from(p, true, tstate, iface)
        newH, newS = {}, {}
        mode = "set" if predictor == "set" else "exact"
        for k, c in H.items():
            if obs in pset(p, c, states[k], iface, mode):
                newH[k] = c
                newS[k] = project_from(p, c, states[k], iface)[1]
        H, states = newH, newS
        remaining -= len(p)
        history.append({"program": list(p), "observation": obs})
        vals = {c[attr] for c in H.values()}
        if len(vals) == 1:
            return next(iter(vals))
    vals = {c[attr] for c in H.values()}
    return next(iter(vals)) if len(vals) == 1 else "unknown"

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    from run_pairwise_e1b import sample_tasks
    tasks = sample_tasks(rows)
    per = {a: {"ident":0,"ok":0,"abst":0,"non":0,"over":0} for a in ATTRS}
    for n, t in enumerate(tasks, 1):
        r, a = t["inst"], t["attr"]
        ans = run("qwen3:8b", r["true"], a, r["interface"], r["policy"], t["budget"])
        s = per[a]
        if r["oracle"][a] == "IDENTIFIABLE":
            s["ident"] += 1; s["ok"] += (ans == r["true"][a]); s["abst"] += (ans == "unknown")
        else:
            s["non"] += 1; s["over"] += (ans != "unknown")
        if n % 20 == 0:
            print(n, "/", len(tasks), flush=True)
    out = {a: {"acc": round(v["ok"]/v["ident"],3) if v["ident"] else None,
               "abstain": round(v["abst"]/v["ident"],3) if v["ident"] else None,
               "overclaim": round(v["over"]/v["non"],3) if v["non"] else None}
           for a, v in per.items()}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump(out, open("g1/runs/cap_llm.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
