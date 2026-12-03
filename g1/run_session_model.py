#!/usr/bin/env python3
"""Formal pairwise session with a configurable model (default qwen3:14b)."""
import json, sys
sys.path.insert(0, 'g1')
from run_session import evaluate
from run_pairwise_e1b import sample_tasks

MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3:14b"

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    out = {"run": run_id, "model": MODEL,
           "llm_prim": evaluate(tasks, "llm_prim", MODEL),
           "cap_llm": evaluate(tasks, "cap_llm", MODEL)}
    tag = MODEL.replace(":", "").replace(".", "")
    json.dump(out, open(f"g1/runs/session_{tag}_{run_id}.json", "w"), ensure_ascii=False, indent=2)
    print(MODEL, run_id, out["llm_prim"]["accuracy"], out["cap_llm"]["accuracy"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
