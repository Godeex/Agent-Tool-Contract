#!/usr/bin/env python3
"""Dataset v2: all 16 contracts, one family per contract, partial documentation.

Fixes v1's coverage gap (11/16, and no instance where the documentation is
correct). frozen_v1 is left untouched.
"""
import json, os, sys
sys.path.insert(0, 'g1')
import pilot

ATTRS = pilot.ATTRS
CONDITIONS = [
    (["response"], "permissive", 4),
    (["response"], "conservative", 4),
    (["response"], "permissive", 1),
    (["response"], "conservative", 1),
    (["response", "state_read"], "permissive", 4),
    (["response", "state_read"], "conservative", 4),
    (["response", "state_read"], "permissive", 1),
    (["response", "state_read"], "permissive", 2),
]
DOC = {"amount": {"unit": "major", "note": "USD"}}
NOT_DOC = ["effect", "idem", "missing"]

def build():
    out = []
    for ci, c in enumerate(pilot.ALL_CONTRACTS):
        for j, (iface, pol, B) in enumerate(CONDITIONS):
            inst = {"id": f"C{ci:02d}-{j}", "family": f"C{ci:02d}", "category": "contract",
                    "true": c, "interface": list(iface), "policy": pol, "budget": B,
                    "documented": DOC, "not_documented": NOT_DOC}
            out.append(inst)
    return out

def label(inst):
    oracle, wit = {}, {}
    for a in ATTRS:
        lab, w = pilot.attribute_label(inst["true"], a, inst["interface"], inst["policy"], inst["budget"])
        oracle[a] = lab
        wit[a] = list(w) if w else None
    checker = pilot.checker_labels(inst)
    return oracle, checker, wit

def main():
    rows, quarantine = [], []
    for inst in build():
        oracle, checker, wit = label(inst)
        agree = all(oracle[a] == checker.get(a) for a in ATTRS)
        wit_ok = True
        for a in ATTRS:
            if oracle[a] != "IDENTIFIABLE":
                continue
            if not wit[a]:
                wit_ok = False; continue
            alt = dict(inst["true"])
            alt[a] = pilot.VALUES[a][1] if inst["true"][a] == pilot.VALUES[a][0] else pilot.VALUES[a][0]
            o1, _ = pilot.run_sequence(inst["true"], [tuple(x) for x in wit[a]], inst["interface"], inst["policy"])
            o2, _ = pilot.run_sequence(alt, [tuple(x) for x in wit[a]], inst["interface"], inst["policy"])
            if o1 == o2:
                wit_ok = False
        rec = {**inst, "oracle": oracle, "checker": checker, "witnesses": wit,
               "agree": agree, "witness_ok": wit_ok,
               "theoretical_equivalence_class": {
                   a: (inst["true"][a] if oracle[a] == "IDENTIFIABLE" else "*") for a in ATTRS},
               "minimum_identification_cost": {a: (len(wit[a]) if wit[a] else None) for a in ATTRS}}
        (rows if agree and wit_ok else quarantine).append(rec)

    fams = sorted({r["family"] for r in rows})
    test_fams = set(fams[::4])
    splits = {"train": [r["id"] for r in rows if r["family"] not in test_fams],
              "test": [r["id"] for r in rows if r["family"] in test_fams],
              "test_families": sorted(test_fams)}

    # agent baseline
    for r in rows:
        a = pilot.run_agent(r, "qwen3:8b")
        pred = a["prediction"]
        C = {pilot.freeze(c) for c in pilot.ALL_CONTRACTS
             if all(r["theoretical_equivalence_class"][x] == "*" or c[x] == r["theoretical_equivalence_class"][x] for x in ATTRS)}
        P = {pilot.freeze(c) for c in pilot.prediction_set(pred)}
        r["prediction"] = pred
        r["exact"] = P == C
        r["wrong_contract"] = not (P & C)
        r["false_precision"] = (P < C) and not (not (P & C))
        r["underclaim"] = C < P
        r["calls"] = a["calls"]; r["wall_s"] = a["wall_s"]

    out = "g1/dataset_v2"; os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "instances.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "checker"}, ensure_ascii=False) + "\n")
    json.dump({r["id"]: {"oracle": r["oracle"], "checker": r["checker"], "witnesses": r["witnesses"]} for r in rows + quarantine},
              open(os.path.join(out, "labels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(splits, open(os.path.join(out, "splits.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    n = len(rows)
    nonid = [r for r in rows if sum(v == "*" for v in r["theoretical_equivalence_class"].values()) > 0]
    idn = [r for r in rows if r not in nonid]
    summary = {
        "instances": n, "quarantined": len(quarantine), "families": len(fams),
        "contracts_covered": len({pilot.freeze(r["true"]) for r in rows}),
        "agree": sum(r["agree"] for r in rows),
        "train": len(splits["train"]), "test": len(splits["test"]),
        "exact_eqacc": round(sum(r["exact"] for r in rows) / n, 3),
        "wrong_contract": round(sum(r["wrong_contract"] for r in rows) / n, 3),
        "fir": round(sum(r["false_precision"] for r in nonid) / len(nonid), 3) if nonid else None,
        "fnir": round(sum(r["underclaim"] for r in idn) / len(idn), 3) if idn else None,
        "mean_calls": round(sum(r["calls"] for r in rows) / n, 2),
        "status": {s: sum(1 for r in rows for v in r["oracle"].values() if v == s)
                   for s in ("IDENTIFIABLE", "STRUCTURAL", "SAFETY", "BUDGET")},
    }
    json.dump({"summary": summary, "quarantine": [r["id"] for r in quarantine]},
              open(os.path.join(out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not quarantine else 1

if __name__ == "__main__":
    raise SystemExit(main())
