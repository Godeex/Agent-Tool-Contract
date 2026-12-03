#!/usr/bin/env python3
"""E3/E7 at the theory level on the frozen dataset.

E3: expanding the observation interface must never remove separability.
E7: tightening the safe action family must never add separability.

Both are checked on every contract that appears in frozen_v1, under four
conditions, using the same oracle as the dataset labels. No model involved.
"""
import json, sys
sys.path.insert(0, 'g1')
import pilot

ATTRS = pilot.ATTRS
CONDS = [
    (["response"], "permissive"),
    (["response"], "conservative"),
    (["response", "state_read"], "permissive"),
    (["response", "state_read"], "conservative"),
]
BUDGET = 4

def labels(true, iface, policy):
    return {a: pilot.attribute_label(true, a, iface, policy, BUDGET)[0] for a in ATTRS}

def main():
    contracts = list(pilot.ALL_CONTRACTS)
    print(f"unique contracts: {len(contracts)}")

    e3_gain = e3_loss = 0
    e7_loss = e7_gain = 0
    details = []
    for t in contracts:
        rp = labels(t, ["response"], "permissive")
        sp = labels(t, ["response", "state_read"], "permissive")
        sc = labels(t, ["response", "state_read"], "conservative")
        for a in ATTRS:
            # E3: state must not turn IDENTIFIABLE into something else
            if rp[a] == "IDENTIFIABLE" and sp[a] != "IDENTIFIABLE":
                e3_loss += 1
                details.append(("E3-LOSS", t, a, rp[a], sp[a]))
            if rp[a] != "IDENTIFIABLE" and sp[a] == "IDENTIFIABLE":
                e3_gain += 1
            # E7: conservative must not create IDENTIFIABLE
            if sc[a] == "IDENTIFIABLE" and sp[a] != "IDENTIFIABLE":
                e7_gain += 1
                details.append(("E7-LOSS", t, a, sp[a], sc[a]))
            if sp[a] == "IDENTIFIABLE" and sc[a] != "IDENTIFIABLE":
                e7_loss += 1
    print(f"E3: dims that became identifiable with state = {e3_gain}; "
          f"violations (identifiable -> not) = {e3_loss}")
    print(f"E7: dims that became unidentifiable under conservative = {e7_loss}; "
          f"violations (unidentifiable -> identifiable) = {e7_gain}")
    if details:
        print("violations:", details[:10])
    else:
        print("no monotonicity violations")

    # safety price: contracts separable permissively but not conservatively
    price = []
    for i, a in enumerate(contracts):
        for b in contracts[i+1:]:
            same_perm = pilot.separable(a, b, ["response","state_read"], "permissive", BUDGET)[0]
            sep_cons = pilot.separable(a, b, ["response","state_read"], "conservative", BUDGET)[0]
            if same_perm and not sep_cons:
                price.append((pilot.freeze(a), pilot.freeze(b)))
    print(f"pairs distinguishable permissively but not conservatively: {len(price)}")
    json.dump({"unique_contracts": len(contracts), "e3_gain": e3_gain, "e3_violations": e3_loss,
               "e7_loss": e7_loss, "e7_violations": e7_gain, "safety_price_pairs": len(price),
               "details": [list(map(str, d)) for d in details]},
              open('g1/runs/e3_e7_theory.json', 'w'), ensure_ascii=False, indent=2)
    return 0 if not details else 1

if __name__ == "__main__":
    raise SystemExit(main())
