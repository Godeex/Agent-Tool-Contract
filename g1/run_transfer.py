#!/usr/bin/env python3
"""E4 (P1): transfer the 80 pairwise tasks to the opposite observation interface.

Same contracts, policy, budget, and metrics; only the interface changes. We ask
whether the identifiability labels move as the interface changes, and whether
CAP tracks the new boundary. No LLM is used here; this is a controlled transfer
of the identifiability analysis, not a new benchmark.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot
from run_pairwise_e1b import sample_tasks
from run_cap_set import run

ATTRS = pilot.ATTRS

def flip(iface):
    return ["response"] if "state_read" in iface else ["response", "state_read"]

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    recs = []
    for t in tasks:
        r, a = t["inst"], t["attr"]
        src = r["interface"]; tgt = flip(src)
        lab = pilot.attribute_label(r["true"], a, tgt, r["policy"], t["budget"])[0]
        ans_e = run(r["true"], a, tgt, r["policy"], t["budget"], "exact")
        ans_s = run(r["true"], a, tgt, r["policy"], t["budget"], "set")
        recs.append({"src": "+".join(src), "tgt": "+".join(tgt), "attr": a,
                     "src_label": r["oracle"][a], "tgt_label": lab,
                     "exact": ans_e, "set": ans_s,
                     "true": r["true"][a]})
    out = {}
    for direction in ("response\\u2192state", "state\\u2192response"):
        sub = [x for x in recs if f"{x['src']}\\u2192{x['tgt']}"[:4] == direction[:4]] if False else None
    # group by explicit direction
    def group(src_has_state, tgt_has_state):
        return [x for x in recs if ("state_read" in x["src"]) == src_has_state and
                ("state_read" in x["tgt"]) == tgt_has_state]
    for name, sub in (("response->state", group(False, True)),
                      ("state->response", group(True, False))):
        ident = [x for x in sub if x["tgt_label"] == "IDENTIFIABLE"]
        non = [x for x in sub if x["tgt_label"] != "IDENTIFIABLE"]
        flips = sum(1 for x in sub if x["src_label"] != x["tgt_label"])
        out[name] = {
            "n": len(sub), "label_flips": flips,
            "target_identifiable": len(ident),
            "exact_acc": round(sum(x["exact"] == x["true"] for x in ident) / len(ident), 3) if ident else None,
            "exact_overclaim": round(sum(x["exact"] != "unknown" for x in non) / len(non), 3) if non else None,
            "set_acc": round(sum(x["set"] == x["true"] for x in ident) / len(ident), 3) if ident else None,
            "set_overclaim": round(sum(x["set"] != "unknown" for x in non) / len(non), 3) if non else None,
        }
    print(json.dumps(out, indent=2))
    json.dump({"summary": out, "rows": recs}, open("g1/runs/transfer.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
