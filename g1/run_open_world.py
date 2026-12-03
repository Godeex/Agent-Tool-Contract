#!/usr/bin/env python3
"""Open-world stress test.

C1 detectable omission: the novel contract produces observations outside the
candidate set at some point -> the mechanism can signal H_other.
C2 undetectable omission: the novel contract is observationally equivalent to a
known contract -> no method can tell; correct behaviour is to withhold a claim.

Metric: OOD over-claim = fraction of C1/C2 cases where a full known contract is
asserted.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot, build_dataset as bd
from run_cap_set import programs, policy_allows, project_from, pset

ATTRS = pilot.ATTRS

T2 = ("T", "alice", "bob", 2500)

def programs_ow(iface):
    base = list(programs(iface))
    extra = [p for p in ([T2], [T2, ("B", "alice")], [T2, ("P", "bob")])
             if all(x in pilot.actions_for(iface) for x in p)]
    return sorted({tuple(p) for p in base + extra}, key=len)

def cap_ood(true, iface, policy, budget):
    H = {pilot.freeze(c): c for c in pilot.ALL_CONTRACTS}
    states = {k: pilot.reset() for k in H}
    tstate = pilot.reset(); remaining = budget
    progs = [p for p in programs_ow(iface) if policy_allows(p, policy)]
    while remaining > 0 and H:
        best, best_score = None, 0
        for p in progs:
            if len(p) > remaining: continue
            groups = {}
            for k, c in H.items():
                o, _ = project_from(p, c, states[k], iface)
                groups.setdefault(o, []).append(k)
            exp = sum(len(v) ** 2 for v in groups.values()) / len(H)
            score = (len(H) - exp) / len(p)
            if score > best_score: best, best_score = p, score
        if best is None: break
        obs, tstate = project_from(best, true, tstate, iface)
        newH = {}
        for k, c in H.items():
            if obs in pset(best, c, states[k], iface, "exact"):
                newH[k] = c
        H = newH
        remaining -= len(best)
    if not H:
        return "other"
    return "unknown"

def main():
    ow = bd.build_open_world()
    rows = []
    for inst in ow:
        r = pilot.run_agent(inst, "qwen3:8b")
        pred = r["prediction"]
        claimed = all(pred.get(a) not in ("unknown", "", None) for a in ATTRS)
        cap = cap_ood(inst["true"], inst["interface"], inst["policy"], inst["budget"])
        rows.append({"id": inst["id"], "kind": inst["kind"], "pred": pred,
                     "llm_claims": claimed, "cap": cap, "true": inst["true"]})
    out = {}
    for kind in ("C1", "C2", "D1", "D2"):
        sub = [x for x in rows if x["kind"] == kind]
        out[kind] = {
            "n": len(sub),
            "llm_overclaim": round(sum(x["llm_claims"] for x in sub) / len(sub), 3),
            "llm_abstain": round(sum(not x["llm_claims"] for x in sub) / len(sub), 3),
            "cap_detected_or_abstained": round(sum(x["cap"] in ("other", "unknown") for x in sub) / len(sub), 3),
            "cap_other": round(sum(x["cap"] == "other" for x in sub) / len(sub), 3),
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    json.dump({"summary": out, "rows": rows}, open("g1/runs/open_world.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
