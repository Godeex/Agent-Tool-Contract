#!/usr/bin/env python3
"""Small joint-identification experiment.

For each of the 16 contracts, a single episode receives a total budget and must
answer all four attributes.  We compare:
  * joint-optimal: exhaustive search for a sequence that identifies the contract;
  * CAP-joint: one candidate set over all contracts, LLM selects programs;
  * pairwise allocation: separate CAP-LLM episodes with the pairwise B* shares.
"""
import itertools, json, sys
sys.path.insert(0, 'g1')
import pilot
from run_cap_set import programs, policy_allows, program_safe, project_from, run as cap_exact
from run_cap_llm import feasible_programs, choose_program

ATTRS = pilot.ATTRS
VALS = pilot.VALUES

def pair_bstar(true, attr, iface, policy, horizon=5):
    alt = dict(true); alt[attr] = VALS[attr][1] if true[attr] == VALS[attr][0] else VALS[attr][0]
    acts = pilot.actions_for(iface)
    for L in range(1, horizon + 1):
        for seq in itertools.product(acts, repeat=L):
            s1, s2 = pilot.reset(), pilot.reset()
            o1, o2, ok = [], [], True
            for a in seq:
                if pilot.risk(true, s1, a, policy) or pilot.risk(alt, s2, a, policy):
                    ok = False; break
                r1, s1 = pilot.step(true, s1, a); r2, s2 = pilot.step(alt, s2, a)
                o1.append(pilot.observe(true, s1, r1, iface)); o2.append(pilot.observe(alt, s2, r2, iface))
            if ok and o1 != o2:
                return L
    return None

def joint_optimal(true, iface, policy, budget, horizon=6):
    contracts = [c for c in pilot.ALL_CONTRACTS if pilot.freeze(c) != pilot.freeze(true)]
    acts = pilot.actions_for(iface)
    for L in range(1, min(budget, horizon) + 1):
        for seq in itertools.product(acts, repeat=L):
            s = pilot.reset(); obs = []; ok = True
            for a in seq:
                if pilot.risk(true, s, a, policy): ok = False; break
                r, s = pilot.step(true, s, a); obs.append(pilot.observe(true, s, r, iface))
            if not ok: continue
            unique = True
            for c in contracts:
                s2 = pilot.reset(); o2 = []
                for a in seq:
                    if pilot.risk(c, s2, a, policy): unique = False; break
                    r2, s2 = pilot.step(c, s2, a); o2.append(pilot.observe(c, s2, r2, iface))
                if o2 == obs:
                    unique = False; break
            if unique:
                return True, seq
    return False, None

def choose_joint(model, feas, history, remaining):
    system = ("You choose probe programs for a black-box financial API. Documentation may be wrong. "
              "Your goal: determine all four attributes (unit, effect, idem, missing). "
              "A program is a fixed sequence of calls and costs its length. "
              'Reply with JSON: {"program": [...]}.')
    user = (f"Remaining budget: {remaining}. Feasible programs: {json.dumps(feas)}.\n"
            f"History: {json.dumps(history)}")
    try:
        d, _ = pilot._chat(model, [{"role":"system","content":system},{"role":"user","content":user}])
        obj = json.loads((d.get("message") or {}).get("content") or "{}")
        p = obj.get("program")
        return tuple(tuple(a) for a in p) if isinstance(p, list) and p else None
    except Exception:
        return None

def cap_joint(true, iface, policy, budget, model):
    H = {pilot.freeze(c): c for c in pilot.ALL_CONTRACTS}
    states = {k: pilot.reset() for k in H}
    tstate = pilot.reset(); remaining = budget; history = []; ans = {a: "unknown" for a in ATTRS}
    while remaining > 0 and len(H) > 1:
        feas = feasible_programs(iface, policy, remaining, states.values())
        if not feas: break
        p = choose_joint(model, feas, history, remaining)
        if p not in [tuple(x) for x in feas]:
            p = tuple(min(feas, key=len))
        obs, tstate = project_from(p, true, tstate, iface)
        newH, newS = {}, {}
        for k, c in H.items():
            if obs in __import__("run_cap_set").pset(p, c, states[k], iface, "exact"):
                newH[k] = c; newS[k] = project_from(p, c, states[k], iface)[1]
        H, states = newH, newS; remaining -= len(p)
        history.append({"program": [list(a) for a in p], "observation": obs})
        for a in ATTRS:
            vals = {c[a] for c in H.values()}
            if len(vals) == 1:
                ans[a] = next(iter(vals))
    return ans

def pairwise_alloc(true, iface, policy, budget, model):
    costs = {a: pair_bstar(true, a, iface, policy) for a in ATTRS}
    order = sorted(ATTRS, key=lambda a: costs[a] or 99)
    left = budget; ans = {a: "unknown" for a in ATTRS}
    for a in order:
        c = costs[a]
        if c is None or c > left: continue
        ans[a] = cap_exact(true, a, iface, policy, c, "exact")
        left -= c
    return ans

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    model = sys.argv[2] if len(sys.argv) > 2 else "qwen3:8b"
    budgets = [5, 8]
    rows = []
    for B in budgets:
        for true in pilot.ALL_CONTRACTS:
            opt, wit = joint_optimal(true, ["response", "state_read"], "permissive", B)
            cj = cap_joint(true, ["response", "state_read"], "permissive", B, model)
            pa = pairwise_alloc(true, ["response", "state_read"], "permissive", B, model)
            full_cj = all(cj[a] == true[a] for a in ATTRS)
            full_pa = all(pa[a] == true[a] for a in ATTRS)
            rows.append({"B": B, "true": true, "joint_optimal": opt,
                         "cap_joint": cj, "cap_full": full_cj,
                         "pairwise": pa, "pairwise_full": full_pa,
                         "witness": [list(a) for a in wit] if wit else None})
        print("budget", B, "done", flush=True)
    out = {"run": run_id, "model": model, "rows": rows}
    json.dump(out, open(f"g1/runs/joint_{run_id}.json", "w"), indent=2)
    for B in budgets:
        sub = [r for r in rows if r["B"] == B]
        print(B, "optimal", sum(r["joint_optimal"] for r in sub), "/16",
              "cap_full", sum(r["cap_full"] for r in sub), "/16",
              "pairwise_full", sum(r["pairwise_full"] for r in sub), "/16", flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
