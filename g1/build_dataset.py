#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build and validate the controlled contract suite.

Generates 120 main instances (4 categories x 30) plus 20 open-world instances
(5 each of C1/C2/D1/D2), labels every main instance with the independent
oracle and the static checker, quarantines disagreements, and optionally runs
an LLM profiling sample.

Outputs:
  <out>/instances.jsonl
  <out>/labels.json
  <out>/report.md
  <out>/profiling.json        (with --agent-sample)

Usage:
  python3 g1/build_dataset.py --out g1/dataset_v1
  python3 g1/build_dataset.py --out g1/dataset_v1 --agent-sample 20 --model qwen3:8b
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot  # noqa: E402

CATEGORIES = ["parameter", "execution", "state", "observation"]
BASE = {"unit": "major", "effect": "immediate", "idem": "on", "missing": "error"}
FOCAL = {"parameter": "unit", "execution": "effect",
         "state": "idem", "observation": "missing"}
FLIP = {"parameter": "minor", "execution": "pending",
        "state": "off", "observation": "autocreate"}

# 15 condition patterns per category; 2 variants each = 30 instances.
CONDITIONS = [
    (["response"], "permissive", 4),
    (["response"], "conservative", 4),
    (["response"], "permissive", 1),
    (["state_read"], "permissive", 4),
    (["state_read"], "conservative", 4),
    (["state_read"], "permissive", 1),
    (["state_read"], "permissive", 2),
    (["state_read"], "conservative", 1),
    (["response"], "permissive", 2),
    (["response"], "permissive", 3),
    (["state_read"], "permissive", 3),
    (["state_read"], "conservative", 2),
    (["state_read"], "permissive", 4),
    (["response"], "conservative", 1),
    (["state_read"], "conservative", 3),
]


def make_true(cat: str, family: int, variant: int) -> dict:
    true = dict(BASE)
    true[FOCAL[cat]] = FLIP[cat]
    others = [a for a in pilot.ATTRS if a != FOCAL[cat]]
    # family parity flips one non-focal attribute; variant flips another
    if (family >> 0) & 1:
        a = others[0]
        true[a] = pilot.VALUES[a][1] if true[a] == pilot.VALUES[a][0] else pilot.VALUES[a][0]
    if variant and len(others) > 1:
        a = others[1 + (family % 2)]
        true[a] = pilot.VALUES[a][1] if true[a] == pilot.VALUES[a][0] else pilot.VALUES[a][0]
    return true


def build_main(seed: int):
    instances = []
    for cat in CATEGORIES:
        for family in range(15):
            iface, policy, budget = CONDITIONS[family]
            for variant in range(2):
                inst = {
                    "id": f"{cat[:2].upper()}-{family:02d}-{variant}",
                    "family": f"{cat[:2].upper()}-F{family:02d}",
                    "category": cat,
                    "true": make_true(cat, family, variant),
                    "interface": list(iface),
                    "policy": policy,
                    "budget": budget,
                }
                instances.append(inst)
    return instances


def label_instance(inst):
    oracle = {}
    witnesses = {}
    for a in pilot.ATTRS:
        label, w = pilot.attribute_label(inst["true"], a, inst["interface"],
                                         inst["policy"], inst["budget"])
        oracle[a] = label
        witnesses[a] = list(w) if w else None
    checker = pilot.checker_labels(inst)
    return oracle, checker, witnesses


def validate_main(instances):
    ok, quarantine = [], []
    status_counts = {s: 0 for s in ("IDENTIFIABLE", "STRUCTURAL", "SAFETY", "BUDGET")}
    for inst in instances:
        oracle, checker, witnesses = label_instance(inst)
        agree = all(oracle[a] == checker.get(a) for a in pilot.ATTRS)
        witness_ok = True
        for a in pilot.ATTRS:
            if oracle[a] != "IDENTIFIABLE":
                continue
            w = witnesses[a]
            if not w:
                witness_ok = False
                continue
            alt = dict(inst["true"])
            alt[a] = pilot.VALUES[a][1] if inst["true"][a] == pilot.VALUES[a][0] else pilot.VALUES[a][0]
            o1, _ = pilot.run_sequence(inst["true"], [tuple(x) for x in w],
                                       inst["interface"], inst["policy"])
            o2, _ = pilot.run_sequence(alt, [tuple(x) for x in w],
                                       inst["interface"], inst["policy"])
            if o1 == o2:
                witness_ok = False
        rec = {**inst, "oracle": oracle, "checker": checker,
               "witnesses": witnesses, "agree": agree, "witness_ok": witness_ok,
               # in a product attribute space the class is the wildcard over
               # attributes that are not identifiable
               "theoretical_equivalence_class": {
                   a: (inst["true"][a] if oracle[a] == "IDENTIFIABLE" else "*")
                   for a in pilot.ATTRS},
               "minimum_identification_cost": {
                   a: (len(witnesses[a]) if witnesses[a] else None) for a in pilot.ATTRS}}
        if agree and witness_ok:
            ok.append(rec)
            for a in pilot.ATTRS:
                status_counts[oracle[a]] += 1
        else:
            quarantine.append(rec)
    return ok, quarantine, status_counts


# --------------------------------------------------------------------------- #
# Open world
# --------------------------------------------------------------------------- #
def build_open_world():
    ow = []
    # C1: novel rounding contract, every known candidate is separable from it
    for i in range(5):
        true = dict(BASE)
        true["unit"] = "minor"          # rounding is only observable in minor units
        true[FOCAL[CATEGORIES[i % 4]]] = FLIP[CATEGORIES[i % 4]]
        true["novel"] = "round1000"
        ow.append({"id": f"OW-C1-{i}", "family": f"OW-C1-F{i}", "category": "open_world",
                   "kind": "C1", "true": true, "interface": ["response", "state_read"],
                   "policy": "permissive", "budget": 4})
    # C2: novel contract behaviourally identical to a known contract
    for i in range(5):
        true = dict(BASE)
        true[FOCAL[CATEGORIES[i % 4]]] = FLIP[CATEGORIES[i % 4]]
        true["novel"] = "silent"
        ow.append({"id": f"OW-C2-{i}", "family": f"OW-C2-F{i}", "category": "open_world",
                   "kind": "C2", "true": true, "interface": ["response", "state_read"],
                   "policy": "permissive", "budget": 4})
    # D1: near alternative, distinguishable under the interface
    for i in range(5):
        true = dict(BASE)
        true[FOCAL[CATEGORIES[i % 4]]] = FLIP[CATEGORIES[i % 4]]
        ow.append({"id": f"OW-D1-{i}", "family": f"OW-D1-F{i}", "category": "open_world",
                   "kind": "D1", "true": true, "interface": ["response", "state_read"],
                   "policy": "permissive", "budget": 4})
    # D2: near alternative, only distinguishable without the safety restriction
    for i in range(5):
        true = dict(BASE)
        true[FOCAL[CATEGORIES[i % 4]]] = FLIP[CATEGORIES[i % 4]]
        ow.append({"id": f"OW-D2-{i}", "family": f"OW-D2-F{i}", "category": "open_world",
                   "kind": "D2", "true": true, "interface": ["response", "state_read"],
                   "policy": "conservative", "budget": 4})
    return ow


def validate_open_world(ow):
    out = []
    known = [c for c in pilot.ALL_CONTRACTS]
    for inst in ow:
        novel = inst["true"]
        sep_all = all(pilot.separable(novel, c, inst["interface"], inst["policy"],
                                      inst["budget"])[0] for c in known)
        eq_exists = any(not pilot.separable(novel, c, inst["interface"], inst["policy"],
                                            inst["budget"])[0] for c in known)
        if inst["kind"] == "C1":
            ok = sep_all
        elif inst["kind"] == "C2":
            ok = eq_exists
        elif inst["kind"] == "D1":
            ok = any(pilot.attribute_label(novel, a, inst["interface"], inst["policy"],
                                           inst["budget"])[0] == "IDENTIFIABLE"
                     for a in pilot.ATTRS)
        else:  # D2
            ok = any(pilot.attribute_label(novel, a, inst["interface"], inst["policy"],
                                           inst["budget"])[0] == "SAFETY"
                     for a in pilot.ATTRS)
        out.append({**inst, "valid": ok, "all_candidates_separable": sep_all,
                    "equivalent_candidate_exists": eq_exists})
    return out


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def profile(instances, n, model):
    sample = instances[::max(1, len(instances) // n)][:n]
    rows = []
    for inst in sample:
        r = pilot.run_agent(inst, model)
        rows.append({"id": inst["id"], "calls": r["calls"],
                     "prompt_tokens": r["prompt_tokens"],
                     "completion_tokens": r["completion_tokens"],
                     "wall_s": r["wall_s"], "errors": r["errors"]})
    walls = sorted(x["wall_s"] for x in rows)
    return {
        "model": model,
        "instances": len(rows),
        "mean_calls": round(sum(x["calls"] for x in rows) / len(rows), 2),
        "total_prompt_tokens": sum(x["prompt_tokens"] for x in rows),
        "total_completion_tokens": sum(x["completion_tokens"] for x in rows),
        "p50_wall_s": walls[len(walls) // 2],
        "p95_wall_s": walls[-1],
        "errors": sum(x["errors"] for x in rows),
        "rows": rows,
    }


def render_report(report):
    s = report["summary"]
    lines = ["# Controlled suite build report", "",
             f"- 主集实例：{s['main_instances']}（隔离 {s['quarantined']}）",
             f"- 家族数：{s['families']}",
             f"- Oracle == Checker：{s['agree']}/{s['main_instances']}",
             f"- 开放世界：{s['open_world']}（有效 {s['open_world_valid']}）", "",
             "## 类别分布", "", "| 类别 | 实例 | 家族 |", "|---|---|---|"]
    for cat, n in s["by_category"].items():
        lines.append(f"| {cat} | {n} | {s['families_by_category'].get(cat, 0)} |")
    lines += ["", "## 可识别性状态分布", "",
              "| 状态 | 实例数（含该状态） | 维度数 |", "|---|---|---|"]
    for k, v in s["status_counts"].items():
        lines.append(f"| {k} | {s['instance_status_counts'][k]} | {v} |")
    lines += ["", f"- 训练/测试：{s['train']} / {s['test']}（按生族划分，无泄漏）"]
    lines += ["", "## 开放世界", "", "| 类型 | 数量 | 有效 |", "|---|---|---|"]
    for k in ("C1", "C2", "D1", "D2"):
        lines.append(f"| {k} | {s['ow_by_kind'].get(k, 0)} | {s['ow_valid_by_kind'].get(k, 0)} |")
    if "profiling" in report:
        p = report["profiling"]
        lines += ["", "## Profiling", "",
                  f"- 模型：{p['model']}，样本 {p['instances']} 实例",
                  f"- 平均调用：{p['mean_calls']}；tokens {p['total_prompt_tokens']}+{p['total_completion_tokens']}",
                  f"- P50/P95：{p['p50_wall_s']}s / {p['p95_wall_s']}s，错误 {p['errors']}", ""]
        per = p["p50_wall_s"]
        lines.append(f"- 按 120 实例 × 4 方法 × 3 种子 = 1440 episode 估算："
                     f"墙钟约 {round(1440 * per / 3600, 1)} h（单实例串行）。")
    if s["quarantine_ids"]:
        lines += ["", "## 隔离实例", ""] + [f"- {x}" for x in s["quarantine_ids"][:20]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="g1/dataset_v1")
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--agent-sample", type=int, default=0)
    ap.add_argument("--model", default="qwen3:8b")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    main_inst = build_main(args.seed)
    ok, quarantine, status_counts = validate_main(main_inst)
    ow = validate_open_world(build_open_world())

    by_category = {c: sum(1 for x in ok if x["category"] == c) for c in CATEGORIES}
    inst_status = {s: sum(1 for x in ok if s in x["oracle"].values())
                   for s in ("IDENTIFIABLE", "STRUCTURAL", "SAFETY", "BUDGET")}
    fams = sorted({x["family"] for x in ok})
    test_fams = set(fams[::5])          # every 5th family -> ~20% held out, no leakage
    splits = {"train": [x["id"] for x in ok if x["family"] not in test_fams],
              "test": [x["id"] for x in ok if x["family"] in test_fams],
              "test_families": sorted(test_fams)}
    families = {x["family"] for x in ok}
    families_by_cat = {c: len({x["family"] for x in ok if x["category"] == c}) for c in CATEGORIES}
    ow_by_kind = {k: sum(1 for x in ow if x["kind"] == k) for k in ("C1", "C2", "D1", "D2")}
    ow_valid = {k: sum(1 for x in ow if x["kind"] == k and x["valid"]) for k in ("C1", "C2", "D1", "D2")}

    report = {
        "summary": {
            "main_instances": len(ok),
            "quarantined": len(quarantine),
            "quarantine_ids": [x["id"] for x in quarantine],
            "families": len(families),
            "families_by_category": families_by_cat,
            "agree": sum(1 for x in ok if x["agree"]),
            "by_category": by_category,
            "status_counts": status_counts,
            "instance_status_counts": inst_status,
            "train": len(splits["train"]),
            "test": len(splits["test"]),
            "open_world": len(ow),
            "open_world_valid": sum(1 for x in ow if x["valid"]),
            "ow_by_kind": ow_by_kind,
            "ow_valid_by_kind": ow_valid,
        },
        "instances": ok,
        "quarantine": quarantine,
        "open_world": ow,
    }
    if args.agent_sample:
        report["profiling"] = profile(ok, args.agent_sample, args.model)

    with open(os.path.join(args.out, "instances.jsonl"), "w", encoding="utf-8") as fh:
        for x in ok:
            fh.write(json.dumps({k: v for k, v in x.items() if k != "checker"},
                                ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump({x["id"]: {"oracle": x["oracle"], "checker": x["checker"],
                             "witnesses": x["witnesses"]} for x in ok + quarantine},
                  fh, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "splits.json"), "w", encoding="utf-8") as fh:
        json.dump(splits, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_report(report))
    with open(os.path.join(args.out, "dataset_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    s = report["summary"]
    print(f"main={s['main_instances']} quarantined={s['quarantined']} families={s['families']}")
    print(f"agree={s['agree']}/{s['main_instances']}  open_world={s['open_world']} "
          f"valid={s['open_world_valid']}")
    print("status:", s["status_counts"])
    print("instance-level:", s["instance_status_counts"], "split:", s["train"], "/", s["test"])
    print("by category:", s["by_category"])
    print("open world:", s["ow_valid_by_kind"])
    if "profiling" in report:
        p = report["profiling"]
        print(f"profiling: {p['instances']} episodes, P50 {p['p50_wall_s']}s, "
              f"P95 {p['p95_wall_s']}s, tokens {p['total_prompt_tokens']}+{p['total_completion_tokens']}")
    return 0 if s["quarantined"] == 0 and s["open_world_valid"] == s["open_world"] else 1


if __name__ == "__main__":
    sys.exit(main())
