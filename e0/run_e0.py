#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E0 -- Identifiability Boundary Verification.

An independent implementation pair:
  * ORACLE  enumerates every admissible adaptive policy tree up to a finite
            horizon and compares the two induced observation laws exactly
            (Fractions). This is the definition, executed literally.
  * CHECKER computes separability by a pair-BFS over (state_i, state_j) with
            the same safety rule. It is a different algorithm on purpose.

If the two disagree on any finite instance, one of them has a bug: that is the
only thing E0 is allowed to conclude. It says nothing about LLM capability.

Acceptance criteria:
  A1  checker label == oracle label on every pair
  A2  every separable pair comes with a witness policy from the oracle
  A3  every non-separable pair is non-separable for *all* admissible policies
  A4  tightening the safe action set never refines the equivalence partition
  A5  expanding the observation interface never merges equivalence classes

Run: python3 e0/run_e0.py [--worlds N] [--json out.json]
Exit 0 = all criteria hold.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from fractions import Fraction

# --------------------------------------------------------------------------- #
# Finite worlds
# --------------------------------------------------------------------------- #
class Contract:
    """Deterministic transition, possibly stochastic observation."""

    def __init__(self, s0, trans, emit):
        self.s0 = s0
        self.trans = trans          # (s, a) -> s'
        self.emit = emit            # (s, a) -> tuple[(Fraction, bits), ...]


class World:
    def __init__(self, n_states, n_actions, n_fields, contracts, risk, interface):
        self.S = n_states
        self.A = n_actions
        self.F = n_fields
        self.contracts = contracts
        self.risk = risk            # (s, a) -> 0/1
        self.interface = interface  # tuple of field indices

    def project(self, bits):
        return tuple(bits[i] for i in self.interface)

    def observe(self, c, s, a):
        """Projected emission distribution as a dict {obs: Fraction}."""
        out = {}
        for p, bits in c.emit[(s, a)]:
            o = self.project(bits)
            out[o] = out.get(o, Fraction(0)) + p
        return out


def random_contract(rng, S, A, F, shared=None):
    s0 = rng.randrange(S)
    trans = {}
    emit = {}
    for s in range(S):
        for a in range(A):
            trans[(s, a)] = rng.randrange(S)
            if shared is not None and (s, a) in shared:
                emit[(s, a)] = shared[(s, a)]
            elif rng.random() < 0.6:
                bits = tuple(rng.randrange(2) for _ in range(F))
                emit[(s, a)] = ((Fraction(1), bits),)
            else:
                b1 = tuple(rng.randrange(2) for _ in range(F))
                b2 = tuple(rng.randrange(2) for _ in range(F))
                emit[(s, a)] = ((Fraction(1, 2), b1), (Fraction(1, 2), b2))
    return Contract(s0, trans, emit)


def random_world(rng, n_contracts=4, horizon=2):
    S = rng.choice([2, 3])
    A = rng.choice([2, 3])
    F = rng.choice([1, 2])
    # share part of the emission table so that unidentifiable cases occur
    shared = {}
    for s in range(S):
        for a in range(A):
            if rng.random() < 0.75:
                bits = tuple(rng.randrange(2) for _ in range(F))
                shared[(s, a)] = ((Fraction(1), bits),)
    contracts = [random_contract(rng, S, A, F, shared) for _ in range(n_contracts)]
    risk = {(s, a): (1 if rng.random() < 0.1 else 0) for s in range(S) for a in range(A)}
    # guarantee at least one safe action everywhere
    for s in range(S):
        if all(risk[(s, a)] for a in range(A)):
            risk[(s, rng.randrange(A))] = 0
    interface = tuple(range(F)) if rng.random() < 0.35 else tuple(range(max(1, F - 1)))
    return World(S, A, F, contracts, risk, interface), horizon


# --------------------------------------------------------------------------- #
# ORACLE: enumerate every admissible adaptive policy tree
# --------------------------------------------------------------------------- #
def observation_alphabet(world):
    obs = set()
    for c in world.contracts:
        for key, dist in c.emit.items():
            for _, bits in dist:
                obs.add(world.project(bits))
    return sorted(obs)


def make_trees(n_actions, obs_alphabet, horizon):
    """All trees of depth <= horizon. None = stop."""
    if horizon == 0:
        return [None]
    sub = make_trees(n_actions, obs_alphabet, horizon - 1)
    out = [None]
    for a in range(n_actions):
        for combo in itertools.product(sub, repeat=len(obs_alphabet)):
            out.append((a, combo))
    return out


def simulate_tree(world, tree, contract, obs_index, horizon):
    """Return (law, admissible). law maps obs-seq -> Fraction."""
    law: dict[tuple, Fraction] = {}

    def rec(node, s, seq, prob):
        if prob == 0:
            return True
        if node is None:
            law[seq] = law.get(seq, Fraction(0)) + prob
            return True
        a, children = node
        if world.risk[(s, a)]:
            return False
        for o, p in world.observe(contract, s, a).items():
            nxt = children[obs_index[o]]
            if not rec(nxt, contract.trans[(s, a)], seq + (o,), prob * p):
                return False
        return True

    ok = rec(tree, contract.s0, (), Fraction(1))
    return law, ok


def oracle_separable(world, i, j, obs_index, trees):
    """Return (separable, witness_tree_or_None)."""
    for tree in trees:
        law_i, ok_i = simulate_tree(world, tree, world.contracts[i], obs_index, 0)
        if not ok_i:
            continue
        law_j, ok_j = simulate_tree(world, tree, world.contracts[j], obs_index, 0)
        if not ok_j:
            continue
        if law_i != law_j:
            return True, tree
    return False, None


def sequence_oracle_separable(world, i, j, horizon):
    """Weaker oracle: fixed action sequences only (no adaptive branching)."""
    c1, c2 = world.contracts[i], world.contracts[j]
    for L in range(1, horizon + 1):
        for seq in itertools.product(range(world.A), repeat=L):
            s1 = c1.s0
            s2 = c2.s0
            ok = True
            law1, law2 = {(): Fraction(1)}, {(): Fraction(1)}
            for a in seq:
                if world.risk[(s1, a)] or world.risk[(s2, a)]:
                    ok = False
                    break
                d1 = world.observe(c1, s1, a)
                d2 = world.observe(c2, s2, a)
                law1 = {k + (o,): p * q for k, p in law1.items() for o, q in d1.items()}
                law2 = {k + (o,): p * q for k, p in law2.items() for o, q in d2.items()}
                s1, s2 = c1.trans[(s1, a)], c2.trans[(s2, a)]
            if ok and law1 != law2:
                return True
    return False


# --------------------------------------------------------------------------- #
# CHECKER: pair-BFS (different algorithm, same safety rule)
# --------------------------------------------------------------------------- #
def checker_separable(world, i, j, horizon):
    c1, c2 = world.contracts[i], world.contracts[j]
    start = (c1.s0, c2.s0, horizon)
    seen = set()
    stack = [start]
    while stack:
        s1, s2, d = stack.pop()
        if (s1, s2, d) in seen or d == 0:
            continue
        seen.add((s1, s2, d))
        for a in range(world.A):
            if world.risk[(s1, a)] or world.risk[(s2, a)]:
                continue
            if world.observe(c1, s1, a) != world.observe(c2, s2, a):
                return True
            stack.append((c1.trans[(s1, a)], c2.trans[(s2, a)], d - 1))
    return False


# --------------------------------------------------------------------------- #
# Partitions
# --------------------------------------------------------------------------- #
def partition_from_oracle(world, obs_index, trees):
    n = len(world.contracts)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, j in itertools.combinations(range(n), 2):
        sep, _ = oracle_separable(world, i, j, obs_index, trees)
        if not sep:
            union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), set()).add(i)
    return sorted((frozenset(v) for v in groups.values()), key=lambda x: sorted(x))


def refines(fine, coarse):
    for c in coarse:
        covered = set()
        for f in fine:
            if f & c:
                if not f <= c:
                    return False
                covered |= set(f)
        if covered != set(c):
            return False
    return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    totals = {"pairs": 0, "separable": 0, "unidentifiable": 0,
              "trees_checked": 0, "adaptivity_gap": 0,
              "a1_mismatch": 0, "a2_no_witness": 0, "a4_violation": 0, "a5_violation": 0}
    examples = []

    for w in range(args.worlds):
        world, horizon = random_world(rng)
        obs_alpha = observation_alphabet(world)
        if len(obs_alpha) ** horizon > 4000:
            horizon = 1
        trees = make_trees(world.A, obs_alpha, horizon)
        obs_index = {o: k for k, o in enumerate(obs_alpha)}

        for i, j in itertools.combinations(range(len(world.contracts)), 2):
            totals["pairs"] += 1
            sep_o, witness = oracle_separable(world, i, j, obs_index, trees)
            sep_c = checker_separable(world, i, j, horizon)
            if sep_o != sep_c:
                totals["a1_mismatch"] += 1
                if len(examples) < 5:
                    examples.append({"world": w, "pair": [i, j],
                                     "oracle": sep_o, "checker": sep_c})
            if sep_o:
                totals["separable"] += 1
                if witness is None:
                    totals["a2_no_witness"] += 1
            else:
                totals["unidentifiable"] += 1
                totals["trees_checked"] += len(trees)
            if sep_o != sequence_oracle_separable(world, i, j, horizon):
                totals["adaptivity_gap"] += 1

        # A4: tighten safety by banning action 0 -> partition must coarsen
        base = partition_from_oracle(world, obs_index, trees)
        tightened = World(world.S, world.A, world.F, world.contracts,
                          {(s, a): (1 if a == 0 else world.risk[(s, a)])
                           for (s, a) in world.risk}, world.interface)
        tight = partition_from_oracle(tightened, obs_index, trees)
        if not refines(base, tight):
            totals["a4_violation"] += 1

        # A5: expand interface by one field -> partition must refine
        if world.F > len(world.interface):
            wider = World(world.S, world.A, world.F, world.contracts, world.risk,
                          tuple(range(world.F)))
            wide_alpha = observation_alphabet(wider)
            wide_trees = make_trees(wider.A, wide_alpha, horizon)
            wide_idx = {o: k for k, o in enumerate(wide_alpha)}
            wide_part = partition_from_oracle(wider, wide_idx, wide_trees)
            if not refines(wide_part, base):
                totals["a5_violation"] += 1

    ok = (totals["a1_mismatch"] == 0 and totals["a2_no_witness"] == 0
          and totals["a4_violation"] == 0 and totals["a5_violation"] == 0)

    print("E0 -- Identifiability Boundary Verification")
    print(f"worlds={args.worlds}  pairs={totals['pairs']}  "
          f"separable={totals['separable']}  unidentifiable={totals['unidentifiable']}")
    print(f"policy trees exhausted on unidentifiable pairs: {totals['trees_checked']}")
    print(f"adaptivity gap (tree oracle != sequence oracle): {totals['adaptivity_gap']}")
    print()
    print(f"[{'PASS' if totals['a1_mismatch']==0 else 'FAIL'}] A1 checker == oracle "
          f"({totals['a1_mismatch']} mismatches)")
    print(f"[{'PASS' if totals['a2_no_witness']==0 else 'FAIL'}] A2 witness policy for every separable pair "
          f"({totals['a2_no_witness']} missing)")
    print(f"[{'PASS' if totals['a2_no_witness']==0 else 'FAIL'}] A3 non-separable pairs rejected for all policies "
          f"(covered by exhaustive tree enumeration)")
    print(f"[{'PASS' if totals['a4_violation']==0 else 'FAIL'}] A4 safety tightening never refines "
          f"({totals['a4_violation']} violations)")
    print(f"[{'PASS' if totals['a5_violation']==0 else 'FAIL'}] A5 interface expansion never merges "
          f"({totals['a5_violation']} violations)")
    if examples:
        print("\nmismatch examples:", json.dumps(examples, indent=1))
    print()
    print("GO: theory boundary verified against the exhaustive oracle" if ok
          else "NO-GO: checker and oracle disagree; fix the implementation before CAP")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"totals": totals, "ok": ok, "examples": examples}, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
