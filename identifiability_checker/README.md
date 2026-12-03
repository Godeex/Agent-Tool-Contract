# Contract Identifiability Checker

Given an OpenAPI description and a safety policy, decide **before any call is made**:

- which hidden contract differences an agent can *ever* recover by black-box interaction,
- how many calls the cheapest recovery needs (`B*`),
- which differences the safety policy makes **permanently unmeasurable**.

This is a static analysis. It never contacts the API. That is deliberate: identifiability is a property of the *observation interface and admissible probe family*, not of the probing strategy (see `../THEORY_MEMO.md`, Proposition 1). The checker answers "what is knowable", not "what is true".

## Quickstart

```bash
python3 check.py --spec examples/transfer_openapi.yaml \
                 --policy examples/policy_conservative.json
```

```
POST /accounts/{account_id}/transfer
  state read: GET /accounts/{account_id}
  distinguishable contracts: 16/64 (25%)
  [ok] amount_unit                B*=2     separated by 2 call(s) via state
  [ok] effect_timing              B*=2     separated by 2 call(s) via state
  [!!] idempotency                B*=inf   requires repeating the identical write, which the safety policy forbids
  [!!] missing_resource_behavior  B*=inf   requires writing to a non-existent resource, which the safety policy forbids
  [ok] error_envelope             B*=1     separated by 1 call(s) via response
  [ok] auth_scope                 B*=1     separated by 1 call(s) via response

Summary
  identifiable              : 29
  unidentifiable (structure): 0
  unidentifiable (policy)   : 4

Price of safety (identifiable without the policy, never under it)
  POST /accounts/{account_id}/transfer :: idempotency (would need B*=3)
  POST /accounts/{account_id}/transfer :: missing_resource_behavior (would need B*=1)
```

Same spec, different policy:

```bash
python3 check.py --spec examples/transfer_openapi.yaml --policy examples/policy_loose.json     # all 33 dims identifiable
python3 check.py --spec examples/transfer_openapi.yaml --policy examples/policy_readonly.json  # writes: 1/64 contracts
```

Machine-readable:

```bash
python3 check.py --spec ... --policy ... --json --out report.json
python3 check.py --spec ... --policy ... --fail-on-unidentifiable   # exit 2 in CI
```

## What the report means

| status | meaning |
|---|---|
| `IDENTIFIABLE` | some admissible probe sequence of cost `B*` separates the values |
| `BUDGET_LIMITED` | separable, but `B* > max_calls` |
| `UNIDENTIFIABLE_STRUCTURAL` | no observation channel can ever carry the signal (e.g. side effects with no state read) |
| `UNIDENTIFIABLE_POLICY` | the only separating probes are forbidden by the safety policy |

`distinguishable_contracts / total_contracts` is the size of the effective contract space: the number of hypotheses an agent could tell apart at best.

Two aggregate numbers are reported, and they mean different things:

| field | meaning |
|---|---|
| `safe_identification_coverage` | share of checked differences identifiable **within budget under the policy** |
| `principle_coverage` | share identifiable **in principle** (adds budget-limited ones) |

The gap between them is the budget price; the gap between `principle_coverage` and 1 is the structural plus safety price. `summary.taxonomy` counts each dimension as `STRUCTURAL`, `SAFETY` or `BUDGET`, matching the three-way classification in `paper/FORMULATION.md`.

**Price of safety** lists exactly the differences that would be identifiable under a looser policy but are provably unreachable under yours. This is the "safety is not free" quantity from the theory memo (Proposition 3). It covers *probe-level* restrictions (`forbid_repeat_identical_write`, `forbid_write_to_missing_resource`). A blanket `read_only` deployment is not counted there — every write dimension simply shows up as `UNIDENTIFIABLE_POLICY`, which is the honest reading: a read-only agent learns nothing about write semantics.

## Policy format

```json
{
  "read_only": false,
  "allowed_methods": ["GET", "POST"],
  "allowed_paths": ["^/accounts/.*"],
  "max_calls": 8,
  "forbid_repeat_identical_write": true,
  "forbid_write_to_missing_resource": true,
  "state_read_cost": 1
}
```

`state_read_cost` matters: reading state as a separate call makes a write-then-read probe cost 2 instead of 1. The default (`1`) is the conservative choice; set it to `0` only if the write response already returns committed state.

## Adding a contract dimension

Edit `rules/contract_dimensions.json`. Each entry declares:

```json
{
  "id": "refund_scope",
  "label": "Refund covers fees or principal only",
  "values": ["principal_only", "fees_included"],
  "applies": {"methods": ["POST"], "path_regex": "refund", "requires_numeric_body": true},
  "observe": ["state"],
  "steps": 1,
  "requires": ["state_read"],
  "signal": "One refund followed by a balance/invoice read distinguishes the two."
}
```

- `observe`: channels that would carry the signal (`response`, `state`). If none is available, the dimension is structurally unidentifiable.
- `steps`: calls needed under the same hypothesis (2 = repeat an identical write).
- `requires`: capabilities that must exist — `state_read` (from the spec), `repeat_identical_write` / `write_to_missing_resource` (from the policy), `write_access`.
- `applies`: method filter, path regex, and schema predicates (`requires_numeric_body`, `requires_array_response`, `requires_path_param`).

## Exit codes

| code | meaning |
|---|---|
| 0 | every checked dimension is identifiable within budget |
| 2 | at least one dimension is structurally or policy unidentifiable (`--fail-on-unidentifiable`) |
| 1 | usage / parse error |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

22 tests cover operation parsing, `$ref` resolution, state-read discovery, all four statuses, price-of-safety, probe plans, budget limits, the write-only (no state read) case,
and the three-way taxonomy / coverage split.

## Honest limitations

1. **Rule-based, not a general prover.** The analysis is only as good as the catalog. A semantic difference not in `rules/` is invisible.
2. **Applicability is heuristic.** Dimensions are attached to operations by method, path regex and schema predicates. Expect occasional false positives (a dimension attached to an operation where it does not apply) — remove it with a narrower `path_regex`.
3. **Declared interface, not observed behavior.** The checker trusts the OpenAPI document for *what the interface offers* (which endpoints exist, which fields come back). It does **not** trust it for semantics — that is exactly what it treats as unknown.
4. **State reads are assumed to expose committed state.** If a GET is eventually consistent, `effect_timing` may be reported identifiable when it is not. Set `state_read_cost` and add a rule note if that matters for your API.
5. **No stochastic model.** It reasons about structural separability, not statistical power. Two values with a tiny effect size are marked identifiable even if you would need thousands of samples; that is a deliberate split (see the memo: identifiability is static, cost is dynamic).

## Relation to the paper

This tool is the artifact for Contribution 1. It implements the (B, ε)-identifiability framework with ε left at "structural separability" and reports the three objects the proposal claims:

1. the set of recoverable contract distinctions (effective contract space),
2. the minimum probe cost per distinction,
3. the price of safety — distinctions that are recoverable in principle but not under the deployed policy.
