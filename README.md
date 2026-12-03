# Anonymous Code and Data Release

This package contains the code and recorded outputs for the paper
*What Can an Agent Know About a Tool? Safe Identifiability of Tool Contracts*.
It is anonymized for review: no author, institution, account, or absolute
user path is included.

## Contents

- `g1/` — controlled contract suite, CAP variants, joint/interface/OOD
  experiments, and all JSON outputs used in the paper.
- `g1/real_tool/` — the SQLite real-library validation (schema/trigger
  contracts, exhaustive labels, CAP and primitive agents).
- `g1/real_api/` — the hosted JSONPlaceholder case study.
- `identifiability_checker/` — static identifiability checker and its rules.
- `e0/` — independent oracle/checker verification.
- `figures/make_figures.py` — regenerates the two paper figures from the
  recorded run files.

## Environment

Python 3.10+ is sufficient. Install dependencies with:

```bash
pip install -r requirements.txt
```

The LLM experiments use a local [Ollama](https://ollama.com/) server with
`qwen3:8b` (main model) and `qwen3:14b` (scale check). Start Ollama and pull
the models first:

```bash
ollama pull qwen3:8b
ollama pull qwen3:14b
```

All commands below are run from the package root. The recorded JSON files in
`g1/runs/` are the exact inputs used for the paper's tables and figures, so the
paper can be checked without rerunning the models.

## Reproducing the Main Results

The five main 8B sessions are recorded as `g1/runs/session_fix1.json` through
`session_fix5.json`. To rerun one session:

```bash
python3 g1/run_session.py fix1
```

Other model conditions:

```bash
# CAP-LLM with set-valued prediction (5 sessions)
for i in 1 2 3 4 5; do python3 g1/run_session_pred.py $i set; done

# Program-level actions without exact prediction (3 sessions)
for i in 1 2 3; do python3 g1/run_program_noexact.py $i; done

# CAP-LLM with the repeat programs removed (3 sessions)
for i in 1 2 3; do python3 g1/run_session_lib.py $i norepeat; done

# Deterministic algorithmic controls (CAP-Set and CAP-exact)
python3 g1/run_cap_set.py

# 14B scale check (3 sessions)
for i in 1 2 3; do python3 g1/run_session_model.py $i qwen3:14b; done

# Independent replication with task-level records (5 sessions)
for i in 1 2 3 4 5; do python3 g1/run_session_records.py $i; done
python3 g1/summarize_sessions.py 'g1/runs/records_[1-5].json'
```

Additional analyses:

```bash
python3 g1/run_joint.py 1 qwen3:8b     # joint identifiability
python3 g1/run_transfer.py              # interface transfer
python3 g1/run_open_world.py            # open-world stress test (8B)
python3 g1/ood_coverage.py              # probe-coverage analysis
python3 g1/run_budget_sweep.py          # budget sweep
python3 g1/run_corruption.py            # filter-corruption stress test
python3 g1/e3_e7_theory.py              # interface/safety label counts
python3 e0/run_e0.py                    # oracle/checker verification
```

Real-library and hosted-API checks:

```bash
python3 g1/real_tool/eval_real.py 1 qwen3:8b
python3 g1/real_api/jsonplaceholder_case.py
```

The hosted case study contacts the public JSONPlaceholder test service and
requires network access. It uses no credentials and no production API.

Figures:

```bash
python3 figures/make_figures.py
```

## Mapping to the Paper

- Main component table: `g1/runs/session_fix1..5.json`,
  `pred_set_1..5.json`, `program_noexact_1..3.json`, `cap_set.json`,
  `lib_norepeat_1..3.json`.
- 14B scale check: `g1/runs/session_qwen314b_1..3.json`.
- Joint identifiability: `g1/runs/joint_1..3.json`.
- Open-world test and probe coverage: `open_world.json`,
  `ood_coverage.json`.
- Filter corruption: `corruption.json`.
- Interface transfer: `transfer.json`.
- Budget sweep: `budget_sweep.json`.
- Real SQLite validation: `real_tool_qwen38b_1..5.json`.
- Hosted API case study: `jsonplaceholder_case.json`.
- Replication/bootstrap: `records_1..5.json`.
- Figures: `figures/fig1_pipeline.pdf`, `figures/fig2_methods.pdf` are
  regenerated from the JSON files; the pipeline schematic is code-driven.

## Notes

- LLM calls use temperature 0, top-k 1, seed 42, JSON output, no streaming.
- Five sessions are independent processes with fresh histories.
- The controlled suite is deterministic; the paper reports session variation
  separately. See the paper's Limitations for scope.
- The checker consumes a structured hypothesis specification, an observation
  interface, and a safety policy; it does not read a hidden ground-truth
  contract or execution outcomes.
