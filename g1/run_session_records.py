#!/usr/bin/env python3
"""Five sessions with task-level records for paired bootstrap."""
import json, sys
sys.path.insert(0, 'g1')
from run_session import evaluate
from run_pairwise_e1b import sample_tasks

def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "1"
    rows = [json.loads(l) for l in open('g1/dataset_v2/instances.jsonl', encoding='utf-8')]
    tasks = sample_tasks(rows)
    a, ra = evaluate(tasks, "llm_prim", "qwen3:8b", True)
    b, rb = evaluate(tasks, "cap_llm", "qwen3:8b", True)
    json.dump({"run": run_id, "llm_prim": a, "cap_llm": b,
               "records": {"llm_prim": ra, "cap_llm": rb}},
              open(f'g1/runs/records_{run_id}.json', 'w'), indent=2)
    print(run_id, a["accuracy"], b["accuracy"], flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
