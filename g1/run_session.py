#!/usr/bin/env python3
"""One independent session: evaluate primitive and CAP-LLM on the 80 pairwise tasks."""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_pairwise_e1b import sample_tasks, llm_answer
from run_cap_llm import run as run_cap_llm

ATTRS = pilot.ATTRS

def evaluate(tasks, method, model="qwen3:8b", return_records=False):
    id_n = id_ok = id_abst = 0
    non_n = non_over = 0
    per = {a: [0, 0] for a in ATTRS}
    records = []
    for t in tasks:
        r, a = t["inst"], t["attr"]
        ans = llm_answer(t, model) if method == "llm_prim" else run_cap_llm(model, r["true"], a, r["interface"], r["policy"], t["budget"])
        if r["oracle"][a] == "IDENTIFIABLE":
            id_n += 1; id_ok += (ans == r["true"][a]); id_abst += (ans == "unknown")
            per[a][1] += 1; per[a][0] += (ans == r["true"][a])
        else:
            non_n += 1; non_over += (ans != "unknown")
        records.append({"task_id": t.get("task_id"), "attr": a,
                        "label": r["oracle"][a], "true": r["true"][a],
                        "pred": ans})
    out = {"accuracy": round(id_ok / id_n, 4), "fnir": round(id_abst / id_n, 4),
            "overclaim": round(non_over / non_n, 4),
            "per_attr": {a: round(v[0] / v[1], 4) for a, v in per.items() if v[1]}}
    return (out, records) if return_records else out

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "0"
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    out = {"run": run_id, "llm_prim": evaluate(tasks, "llm_prim"),
           "cap_llm": evaluate(tasks, "cap_llm")}
    json.dump(out, open(f"g1/runs/session_{run_id}.json", "w"), ensure_ascii=False, indent=2)
    print(run_id, out["llm_prim"]["accuracy"], out["cap_llm"]["accuracy"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
