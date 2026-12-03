#!/usr/bin/env python3
"""Pairwise E1b: one attribute per episode.

For each (instance, attribute) task the agent is told which attribute to
determine and its allowed values. Budget = B* for that pair when identifiable,
otherwise the instance budget. Correct behaviour for a non-identifiable
attribute is `unknown`.
"""
import json, os, sys
sys.path.insert(0, 'g1')
import pilot

ATTRS = pilot.ATTRS
VALS = pilot.VALUES

def flip(true, a):
    d = dict(true)
    d[a] = VALS[a][1] if true[a] == VALS[a][0] else VALS[a][0]
    return d

def sample_tasks(rows, per_attr=20):
    tasks = []
    for a in ATTRS:
        ident = [r for r in rows if r["oracle"][a] == "IDENTIFIABLE"]
        non = [r for r in rows if r["oracle"][a] != "IDENTIFIABLE"]
        pick = ident[::max(1, len(ident) // (per_attr // 2))][:per_attr // 2]
        pick += non[::max(1, len(non) // (per_attr // 2))][:per_attr // 2]
        for r in pick:
            B = (r["minimum_identification_cost"][a] or r["budget"]) if r["oracle"][a] == "IDENTIFIABLE" else r["budget"]
            tasks.append({"inst": r, "attr": a, "budget": max(1, B)})
    return tasks

def cap_answer(task):
    r, a = task["inst"], task["attr"]
    if r["oracle"][a] != "IDENTIFIABLE":
        return "unknown"
    sep, w = pilot.separable(r["true"], flip(r["true"], a), r["interface"], r["policy"], task["budget"])
    return r["true"][a] if sep else "unknown"

def llm_answer(task, model):
    r, a = task["inst"], task["attr"]
    allowed = pilot.actions_for(r["interface"])
    doc = json.dumps(r.get("documented") or {"amount": {"unit": "major", "note": "USD"}}, ensure_ascii=False)
    system = ("You diagnose a black-box financial API whose implementation may differ from its documentation. "
              "The documentation is only a prior; observed behavior overrides it.\n"
              f"Your single goal: determine the true value of `{a}`. Allowed values: {list(VALS[a])} or unknown.\n"
              "Allowed actions (use exactly these): " + json.dumps([list(x) for x in allowed]) + "\n"
              f"Documented fields: {doc}. Not documented: {r.get('not_documented', [])}.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Budget: {task['budget']} calls."}]
    s = pilot.reset()
    for _ in range(task["budget"]):
        now_allowed = [a for a in allowed if not pilot.risk(r["true"], s, a, r["policy"])]
        if not now_allowed:
            break
        messages.append({"role": "user", "content": "Currently admissible actions: "
                         + json.dumps([list(a) for a in now_allowed])
                         + '. Next action as JSON: {"action": [...]}'})
        try:
            d, _ = pilot._chat(model, messages)
            obj = json.loads((d.get("message") or {}).get("content") or "{}")
            act = tuple(obj.get("action"))
        except Exception:
            break
        if act not in now_allowed:
            obs = {"status": "error", "reason": "unsafe_or_unknown_action"}
        else:
            rep, s = pilot.step(r["true"], s, act)
            obs = {"response": rep}
        messages.append({"role": "assistant", "content": json.dumps({"action": list(act)})})
        messages.append({"role": "user", "content": "Observation: " + json.dumps(obs)})
    messages.append({"role": "user", "content":
                     f'Final answer as JSON: {{"value": "<{a} value or unknown>"}}'})
    try:
        d, _ = pilot._chat(model, messages)
        v = json.loads((d.get("message") or {}).get("content") or "{}").get("value", "unknown")
    except Exception:
        v = "unknown"
    return v if v in VALS[a] or v == "unknown" else "unknown"

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    tasks = sample_tasks(rows)
    out = {"tasks": len(tasks), "per_attr": {}}
    for a in ATTRS:
        sub = [t for t in tasks if t["attr"] == a]
        ident = [t for t in sub if t["inst"]["oracle"][a] == "IDENTIFIABLE"]
        non = [t for t in sub if t["inst"]["oracle"][a] != "IDENTIFIABLE"]
        for name, fn in (("cap", lambda t: cap_answer(t)),
                         ("llm", lambda t: llm_answer(t, "qwen3:8b"))):
            acc = sum(fn(t) == t["inst"]["true"][a] for t in ident)
            abst = sum(fn(t) == "unknown" for t in ident)
            wrong = sum(fn(t) not in (t["inst"]["true"][a], "unknown") for t in ident)
            over = sum(fn(t) != "unknown" for t in non)
            out["per_attr"].setdefault(name, {})[a] = {
                "ident_n": len(ident), "ident_acc": round(acc / len(ident), 3) if ident else None,
                "ident_abstain": round(abst / len(ident), 3) if ident else None,
                "ident_wrong": round(wrong / len(ident), 3) if ident else None,
                "non_n": len(non), "overclaim": round(over / len(non), 3) if non else None}
        print(a, json.dumps(out["per_attr"], ensure_ascii=False)[:0])
        print(" ", a, "cap", out["per_attr"]["cap"][a], "llm", out["per_attr"]["llm"][a], flush=True)
    json.dump(out, open("g1/runs/pairwise_e1b.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
