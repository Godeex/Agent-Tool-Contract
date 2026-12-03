#!/usr/bin/env python3
"""E6: accuracy and abstention as the pairwise budget varies."""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_cap_set import run
from run_pairwise_e1b import sample_tasks

ATTRS = pilot.ATTRS

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    out = {}
    for B in (1, 2, 3, 4, 5, 6):
        ident = {"n": 0, "ok": 0, "abstain": 0}
        non = {"n": 0, "over": 0}
        for t in tasks:
            r, a = t["inst"], t["attr"]
            ans = run(r["true"], a, r["interface"], r["policy"], B, "exact")
            lab = pilot.attribute_label(r["true"], a, r["interface"], r["policy"], B)[0]
            if lab == "IDENTIFIABLE":
                ident["n"] += 1
                ident["ok"] += (ans == r["true"][a])
                ident["abstain"] += (ans == "unknown")
            else:
                non["n"] += 1
                non["over"] += (ans != "unknown")
        out[B] = {"identifiable_n": ident["n"],
                  "accuracy": round(ident["ok"] / ident["n"], 3) if ident["n"] else None,
                  "abstain": round(ident["abstain"] / ident["n"], 3) if ident["n"] else None,
                  "overclaim": round(non["over"] / non["n"], 3) if non["n"] else None}
        print(B, out[B])
    json.dump(out, open("g1/runs/budget_sweep.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
