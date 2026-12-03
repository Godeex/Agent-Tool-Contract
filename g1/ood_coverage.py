#!/usr/bin/env python3
"""OOD probe-coverage analysis: does adding a perturbed-amount probe recover
detectable omissions without rejecting known contracts?"""
import json, sys
sys.path.insert(0, 'g1')
import pilot, build_dataset as bd
from run_cap_set import project_from, pset

PROBES = [[("T", "alice", "bob", 1234), ("B", "alice")],
          [("T", "alice", "bob", 1234), ("P", "bob")]]

def probe_detects(inst, prog):
    obs, _ = project_from(prog, inst["true"], pilot.reset(), inst["interface"])
    survivors = 0
    for c in pilot.ALL_CONTRACTS:
        if obs in pset(prog, c, pilot.reset(), inst["interface"], "exact"):
            survivors += 1
    return survivors == 0

def main():
    ow = bd.build_open_world()
    out = {"probes": [[list(a) for a in p] for p in PROBES], "cases": []}
    for inst in ow:
        out["cases"].append({"id": inst["id"], "kind": inst["kind"],
                             "detected_by_extra": any(probe_detects(inst, p) for p in PROBES)})
    for kind in ("C1", "C2", "D1", "D2"):
        sub = [c for c in out["cases"] if c["kind"] == kind]
        out[kind] = {"n": len(sub), "detected": sum(c["detected_by_extra"] for c in sub)}
    json.dump(out, open("g1/runs/ood_coverage.json", "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("C1","C2","D1","D2")}, indent=2))

if __name__ == "__main__":
    raise SystemExit(main())
