#!/usr/bin/env python3
"""CAP-LLM with the repeat programs removed from the library (3 sessions)."""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_pairwise_e1b import sample_tasks
from run_cap_llm import run as cap

ATTRS = pilot.ATTRS

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    mode = sys.argv[2] if len(sys.argv) > 2 else "norepeat"
    rows = [json.loads(l) for l in open('g1/dataset_v2/instances.jsonl', encoding='utf-8')]
    tasks = sample_tasks(rows)
    ident = {"n": 0, "ok": 0, "abst": 0}; non = {"n": 0, "over": 0}
    per = {a: [0, 0] for a in ATTRS}
    for t in tasks:
        r, a = t["inst"], t["attr"]
        ans = cap("qwen3:8b", r["true"], a, r["interface"], r["policy"], t["budget"],
                  drop_repeat=(mode == "norepeat"))
        if r["oracle"][a] == "IDENTIFIABLE":
            ident["n"] += 1; ident["ok"] += (ans == r["true"][a]); ident["abst"] += (ans == "unknown")
            per[a][1] += 1; per[a][0] += (ans == r["true"][a])
        else:
            non["n"] += 1; non["over"] += (ans != "unknown")
    out = {"run": run_id, "mode": mode,
           "accuracy": round(ident["ok"]/ident["n"], 4), "fnir": round(ident["abst"]/ident["n"], 4),
           "overclaim": round(non["over"]/non["n"], 4),
           "per_attr": {a: round(v[0]/v[1], 4) for a, v in per.items() if v[1]}}
    json.dump(out, open(f'g1/runs/lib_{mode}_{run_id}.json', 'w'), indent=2)
    print(mode, run_id, out["accuracy"], out["fnir"], out["overclaim"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
