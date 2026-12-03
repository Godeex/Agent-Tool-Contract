#!/usr/bin/env python3
"""Summarise independent sessions for the paper (mean, SD, range, paired gain)."""
import glob, json, statistics, sys

def load(paths):
    return [json.load(open(p, encoding="utf-8")) for p in paths]

def stats(xs):
    return {"mean": round(100 * statistics.mean(xs), 2),
            "sd": round(100 * statistics.pstdev(xs), 2),
            "min": round(100 * min(xs), 2), "max": round(100 * max(xs), 2)}

def report(paths, label):
    rows = load(paths)
    print(label, "n=", len(rows))
    for m in ("llm_prim", "cap_llm"):
        acc = [r[m]["accuracy"] for r in rows]
        fnir = [r[m]["fnir"] for r in rows]
        over = [r[m]["overclaim"] for r in rows]
        print(" ", m, "acc", stats(acc), "fnir", stats(fnir), "over", stats(over))
        for a in ("unit", "effect", "idem", "missing"):
            vals = [r[m]["per_attr"].get(a, 0) for r in rows]
            print("   ", a, stats(vals))
    gains = [r["cap_llm"]["accuracy"] - r["llm_prim"]["accuracy"] for r in rows]
    print("  paired gain", stats(gains))

if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else "g1/runs/session_fix[1-5].json"
    report(sorted(glob.glob(pattern)), pattern)
