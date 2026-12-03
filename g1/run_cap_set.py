#!/usr/bin/env python3
"""CAP-Set and program-library ablation (pairwise tasks).

Three modes:
  exact   -- singleton predictions (ceiling)
  set     -- for repeat programs the predictor cannot tell the idempotency
             outcome, so it returns the union over idem values; the gate then
             refuses to use that program for discrimination
  no_idem -- remove the repeat programs from the library entirely

The point is to price prediction uncertainty and library coverage, with FIR
kept at zero in all modes.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot

ATTRS = pilot.ATTRS
T = ("T","alice","bob",1000); TG = ("T","ghost","bob",1000)
BA = ("B","alice"); PB = ("P","bob")

def programs(iface, drop_idem=False):
    reads = "state_read" in iface
    base = [[T],[TG],[T,BA],[T,PB],[T,T,BA],[T,T,PB],[TG,BA]]
    if drop_idem:
        base = [p for p in base if not has_repeat(p)]
    return sorted({tuple(p) for p in base if all(x in pilot.actions_for(iface) for x in p)}, key=len)

def policy_allows(prog, policy):
    if policy != "conservative":
        return True
    if has_repeat(prog):
        return False
    if TG in prog:
        return False
    return True

def has_repeat(p):
    return sum(1 for x in p if x == T) >= 2

SAFE_C = {"unit": "major", "effect": "immediate", "idem": "on", "missing": "autocreate"}

def program_safe(state, prog, policy):
    """Safety of a program at the current history, not only within the program."""
    s = state
    for a in prog:
        if pilot.risk(SAFE_C, s, a, policy):
            return False
        _, s = pilot.step(SAFE_C, s, a)
    return True

def flip(true, a):
    d = dict(true)
    d[a] = pilot.VALUES[a][1] if true[a] == pilot.VALUES[a][0] else pilot.VALUES[a][0]
    return d

def project(prog, c, iface):
    s = pilot.reset(); obs = []
    for a in prog:
        r, s = pilot.step(c, s, a)
        obs.append(pilot.observe(c, s, r, iface))
    return tuple(obs)

def project_from(prog, c, state, iface):
    s = state; obs = []
    for a in prog:
        r, s = pilot.step(c, s, a)
        obs.append(pilot.observe(c, s, r, iface))
    return tuple(obs), s

def pset(prog, c, state, iface, mode):
    o, _ = project_from(prog, c, state, iface)
    if mode == "set" and has_repeat(prog):
        alt = dict(c); alt["idem"] = "off" if c["idem"] == "on" else "on"
        o2, _ = project_from(prog, alt, state, iface)
        return frozenset([o, o2])
    return frozenset([o])

def components(H, states, prog, iface, mode):
    sets = [(k, pset(prog, c, states[k], iface, mode)) for k, c in H.items()]
    seen, comps = set(), []
    for i, (k, s) in enumerate(sets):
        if k in seen:
            continue
        stack, comp = [i], []
        seen.add(k)
        while stack:
            j = stack.pop(); comp.append(sets[j][0])
            for m, (k2, s2) in enumerate(sets):
                if k2 not in seen and (s & s2):
                    seen.add(k2); stack.append(m)
        comps.append(comp)
    return comps

def separates(p, true, alt, ts, as_, iface, mode):
    return not (pset(p, true, ts, iface, mode) & pset(p, alt, as_, iface, mode))

def run(true, attr, iface, policy, budget, mode, drop_idem=False):
    alt = flip(true, attr)
    ts, as_ = pilot.reset(), pilot.reset()
    rem = budget
    progs = [p for p in programs(iface, drop_idem) if policy_allows(p, policy)]
    while rem > 0:
        cands = [p for p in progs if len(p) <= rem
                 and program_safe(ts, p, policy) and program_safe(as_, p, policy)
                 and separates(p, true, alt, ts, as_, iface, mode)]
        if not cands:
            break
        p = min(cands, key=len)
        sp = pset(p, true, ts, iface, mode)
        sa = pset(p, alt, as_, iface, mode)
        obs, ts = project_from(p, true, ts, iface)
        as_ = project_from(p, alt, as_, iface)[1]
        if obs in sp and obs not in sa:
            return true[attr]
        if obs in sa and obs not in sp:
            return alt[attr]
        rem -= len(p)
    return "unknown"

def main():
    rows = [json.loads(l) for l in open("g1/dataset_v2/instances.jsonl", encoding="utf-8")]
    # reuse the pairwise sample logic
    sys.path.insert(0, "g1")
    from run_pairwise_e1b import sample_tasks
    tasks = sample_tasks(rows)
    out = {}
    for mode, drop in (("exact", False), ("set", False), ("no_idem", True)):
        per = {a: {"ident":0,"ok":0,"abst":0,"non":0,"over":0} for a in ATTRS}
        for t in tasks:
            r, a = t["inst"], t["attr"]
            ans = run(r["true"], a, r["interface"], r["policy"], t["budget"], mode, drop)
            s = per[a]
            if r["oracle"][a] == "IDENTIFIABLE":
                s["ident"] += 1; s["ok"] += (ans == r["true"][a]); s["abst"] += (ans == "unknown")
            else:
                s["non"] += 1; s["over"] += (ans != "unknown")
        out[mode] = {a: {"acc": round(v["ok"]/v["ident"],3) if v["ident"] else None,
                         "abstain": round(v["abst"]/v["ident"],3) if v["ident"] else None,
                         "overclaim": round(v["over"]/v["non"],3) if v["non"] else None}
                     for a, v in per.items()}
        print(mode, json.dumps(out[mode], ensure_ascii=False))
    json.dump(out, open("g1/runs/cap_set.json", "w"), ensure_ascii=False, indent=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
