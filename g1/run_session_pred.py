#!/usr/bin/env python3
"""CAP-LLM with a set-valued outcome predictor (2x2 ablation)."""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_pairwise_e1b import sample_tasks
from run_cap_llm import run as cap

ATTRS = pilot.ATTRS

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    predictor = sys.argv[2] if len(sys.argv) > 2 else "set"
    rows = [json.loads(l) for l in open('g1/dataset_v2/instances.jsonl', encoding='utf-8')]
    tasks = sample_tasks(rows)
    ident = {"n": 0, "ok": 0, "abst": 0}; non = {"n": 0, "over": 0}
    per = {a: [0, 0] for a in ATTRS}
    for t in tasks:
        r, a = t["inst"], t["attr"]
        ans = cap("qwen3:8b", r["true"], a, r["interface"], r["policy"], t["budget"],
                  predictor=predictor)
        if r["oracle"][a] == "IDENTIFIABLE":
            ident["n"] += 1; ident["ok"] += (ans == r["true"][a]); ident["abst"] += (ans == "unknown")
            per[a][1] += 1; per[a][0] += (ans == r["true"][a])
        else:
            non["n"] += 1; non["over"] += (ans != "unknown")
    out = {"run": run_id, "predictor": predictor,
           "accuracy": round(ident["ok"]/ident["n"], 4), "fnir": round(ident["abst"]/ident["n"], 4),
           "overclaim": round(non["over"]/non["n"], 4),
           "per_attr": {a: round(v[0]/v[1], 4) for a, v in per.items() if v[1]}}
    json.dump(out, open(f'g1/runs/pred_{predictor}_{run_id}.json', 'w'), indent=2)
    print(predictor, run_id, out["accuracy"], out["fnir"], out["overclaim"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
