#!/usr/bin/env python3
"""Prediction-corruption stress test for the candidate filter.

At each filtering step, with probability p the true contract is dropped from the
survivor set (an unsound filter).  We measure how over-claim and accuracy move.
"""
import json, random, sys
sys.path.insert(0, 'g1')
import pilot
from run_cap_set import programs, policy_allows, program_safe, project_from, pset, flip, separates
from run_pairwise_e1b import sample_tasks

ATTRS = pilot.ATTRS

def run(true, attr, iface, policy, budget, p, rng):
    alt = flip(true, attr)
    H = {pilot.freeze(c): c for c in pilot.ALL_CONTRACTS}
    states = {k: pilot.reset() for k in H}
    tstate = pilot.reset(); rem = budget
    # systematic omission of the true attribute value (unsound filter)
    if rng.random() < p:
        H = {k: c for k, c in H.items() if c[attr] != true[attr]}
    while rem > 0 and H:
        progs = [x for x in programs(iface)
                 if len(x) <= rem and policy_allows(x, policy)
                 and program_safe(tstate, x, policy)]
        cands = [x for x in progs if separates(x, true, alt, tstate, pilot.reset(), iface, "exact")]
        if not cands:
            break
        prog = min(cands, key=len)
        obs, tstate = project_from(prog, true, tstate, iface)
        newH, newS = {}, {}
        for k, c in H.items():
            if obs in pset(prog, c, states[k], iface, "exact"):
                newH[k] = c; newS[k] = project_from(prog, c, states[k], iface)[1]
        H, states = newH, newS
        if rng.random() < p:
            H = {k: c for k, c in H.items() if c[attr] != true[attr]}
        rem -= len(prog)
        vals = {c[attr] for c in H.values()}
        if len(vals) == 1:
            return next(iter(vals))
    vals = {c[attr] for c in H.values()}
    return next(iter(vals)) if len(vals) == 1 else "unknown"

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    out = {}
    for p in (0.0, 0.05, 0.1, 0.2):
        idn = non = ok = abst = over = 0
        for seed in range(20):
            rng = random.Random(seed)
            for t in tasks:
                r, a = t["inst"], t["attr"]
                ans = run(r["true"], a, r["interface"], r["policy"], t["budget"], p, rng)
                if r["oracle"][a] == "IDENTIFIABLE":
                    idn += 1; ok += (ans == r["true"][a]); abst += (ans == "unknown")
                else:
                    non += 1; over += (ans != "unknown")
        out[str(p)] = {"acc": round(ok/idn, 4), "fnir": round(abst/idn, 4),
                       "overclaim": round(over/non, 4), "n_id": idn, "n_non": non}
        print(p, out[str(p)], flush=True)
    json.dump(out, open("g1/runs/corruption.json", "w"), indent=2)

if __name__ == "__main__":
    raise SystemExit(main())
