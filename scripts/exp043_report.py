#!/usr/bin/env python3
"""exp-043 (ADR 0049): BEFORE vs AFTER the mechanical compile repair, per arm, hop and split.

Reads, for every arm, the strict exp-039 compile-execute run of the stored decompositions
(BEFORE) and the strict run of the repaired copy (AFTER), both produced by the UNCHANGED
``scripts/run_metaqa_compile_execute.py``, plus the oracle's strict run. Scores every item of the
750-question set with ``metaqa_arm_report.score_arm`` (the exp-039 definitions: EM = exact set,
any-hit, RHits@1; a failed row scores 0) and reports, on the same items:

- per arm x stage x split (all / dev / held-out) x hop (1, 2, 3, all): EM, any-hit, RHits@1,
  compiled, executed, each with a seeded percentile-bootstrap 95% CI;
- per arm: repaired-item counts (touched, text changed, newly compiled / executed / EM), per
  repair class, and items that lost EM (must be 0: only items without an answer are touched);
- sensitivity: AFTER EM with every item that used a reversed ``[#k] >> P`` step counted as 0;
- exp-039's pre-declared family (ft vs prompted per model per hop, exact McNemar on EM, Holm
  m = 6) on BEFORE (recomputed) and on AFTER (a secondary, labelled family).

    python scripts/exp043_report.py --arm qwen_prompted=runs/exp-043/before/qwen_prompted/ce,runs/exp-043/after/qwen_prompted/ce \
        ... --oracle runs/exp-043/before/oracle/ce --dev-split experiments/exp-043/dev_split.json --out experiments/exp-043/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp043_dev_split import eval_questions, load_dev_questions  # noqa: E402
from metaqa_arm_report import boot_ci, holm, load_gold, mcnemar_exact_p, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

REPORTED = ("em", "any_hit", "rhits1", "compiled", "executed")
COMPARISONS = (("mistral_ft", "mistral_prompted"), ("qwen_ft", "qwen_prompted"))
HOPS = (1, 2, 3)


def cell(rows: Dict[str, dict], qs: List[str], seed: int, iters: int, alpha: float) -> dict:
    out: dict = {"n": len(qs)}
    rng = np.random.default_rng(seed)
    for m in REPORTED:
        x = np.array([rows[q][m] for q in qs])
        out[m] = {"mean": float(x.mean()), "count": int(round(x.sum())) if m in ("em", "any_hit", "compiled", "executed")
                  else None, "ci95": boot_ci(x, rng, iters, alpha)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=BEFORE_CE,AFTER_CE")
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--dev-split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="metaqa_arm_report.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    seed, iters, alpha = int(require(cfg, "seed")), int(require(cfg, "bootstrap_iterations")), float(require(cfg, "alpha"))
    sub = require(cfg, "analysis_subdir")
    gold = load_gold(paths, cfg, Path(paths["data_root_resolved"]))
    dev = load_dev_questions(args.dev_split, eval_questions())
    if not dev <= set(gold):
        raise SystemExit("dev split questions are not all in the evaluation set")

    splits = {"all": set(gold), "dev": dev, "heldout": set(gold) - dev}

    def qset(split: str, hop) -> List[str]:
        return sorted(q for q in splits[split] if hop == "all" or gold[q][0] == hop)

    arms: Dict[str, Dict[str, Dict[str, dict]]] = {}
    repaired_rows: Dict[str, Dict[str, dict]] = {}
    for spec in args.arm:
        name, dirs = spec.split("=", 1)
        before, after = dirs.split(",")
        arms[name] = {"before": score_arm(Path(before) / sub, gold), "after": score_arm(Path(after) / sub, gold)}
        pred = json.loads((Path(after) / "metaqa_e2e_config.json").read_text(encoding="utf-8"))
        ppath = Path(pred.get("predictions") or pred.get("predictions_path") or "")
        if not ppath.is_file():
            raise SystemExit(f"{name}: cannot find the repaired predictions the AFTER run read ({ppath})")
        repaired_rows[name] = {r["question"]: r for r in json.loads(ppath.read_text(encoding="utf-8"))}
    oracle = score_arm(args.oracle / sub, gold)

    per_arm: dict = {}
    for name, st in arms.items():
        per_arm[name] = {}
        for stage in ("before", "after"):
            per_arm[name][stage] = {split: {str(h): cell(st[stage], qset(split, h), seed, iters, alpha)
                                            for h in (*HOPS, "all")} for split in splits}
        # sensitivity: reversed placeholder-arrow items counted as failures
        sens = {q: dict(r) for q, r in st["after"].items()}
        n_rev = 0
        for q, row in repaired_rows[name].items():
            if row.get("exp043_arrow_ref_reversed_steps"):
                n_rev += 1
                sens[q] = {m: 0.0 for m in sens[q]}
        per_arm[name]["after_no_reversed_arrow_refs"] = {
            "items_with_reversed_arrow_ref": n_rev,
            "all": {str(h): cell(sens, qset("all", h), seed, iters, alpha) for h in (*HOPS, "all")}}

    per_arm["oracle"] = {"before": {split: {str(h): cell(oracle, qset(split, h), seed, iters, alpha)
                                            for h in (*HOPS, "all")} for split in splits}}

    # repair accounting
    repairs: dict = {}
    for name, st in arms.items():
        acc: dict = {"per_hop": {}, "per_class": {}}
        for h in (*HOPS, "all"):
            qs = qset("all", h)
            b, a = st["before"], st["after"]
            rows = repaired_rows[name]
            acc["per_hop"][str(h)] = {
                "not_executed_before": sum(1 for q in qs if not b[q]["executed"]),
                "text_changed": sum(1 for q in qs if rows[q]["decomposition"] != rows[q]["exp043_decomposition_exp039"]),
                "newly_compiled": sum(1 for q in qs if a[q]["compiled"] and not b[q]["compiled"]),
                "newly_executed": sum(1 for q in qs if a[q]["executed"] and not b[q]["executed"]),
                "newly_em": sum(1 for q in qs if a[q]["em"] and not b[q]["em"]),
                "lost_em": sum(1 for q in qs if b[q]["em"] and not a[q]["em"]),
                "lost_executed": sum(1 for q in qs if b[q]["executed"] and not a[q]["executed"]),
            }
        for q, row in repaired_rows[name].items():
            for c in row.get("exp043_repair_classes") or []:
                d = acc["per_class"].setdefault(c, {"items_fired": 0, "newly_executed": 0, "newly_em": 0})
                d["items_fired"] += 1
                d["newly_executed"] += int(st["after"][q]["executed"] and not st["before"][q]["executed"])
                d["newly_em"] += int(st["after"][q]["em"] and not st["before"][q]["em"])
        repairs[name] = acc

    # exp-039's pre-declared family, on BEFORE and on AFTER
    families: dict = {}
    for stage in ("before", "after"):
        fam = []
        for a, b in COMPARISONS:
            if a not in arms or b not in arms:
                fam.append({"a": a, "b": b, "skipped": "arm not supplied"})
                continue
            for h in HOPS:
                qs = qset("all", h)
                ea = np.array([arms[a][stage][q]["em"] for q in qs])
                eb = np.array([arms[b][stage][q]["em"] for q in qs])
                oa, ob = int(((ea == 1) & (eb == 0)).sum()), int(((ea == 0) & (eb == 1)).sum())
                fam.append({"a": a, "b": b, "hop": h, "n": len(qs), "em_a": float(ea.mean()), "em_b": float(eb.mean()),
                            "difference": float(ea.mean() - eb.mean()), "only_a": oa, "only_b": ob,
                            "mcnemar_exact_p": mcnemar_exact_p(oa, ob)})
        done = [c for c in fam if "skipped" not in c]
        for c, hp in zip(done, holm([c["mcnemar_exact_p"] for c in done])):
            c["holm_p"], c["holm_family_size"], c["significant_holm"] = hp, len(done), bool(hp < alpha)
        families[stage] = fam

    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "evaluation_set_size": len(gold), "dev_items": len(dev), "heldout_items": len(gold) - len(dev),
           "label": "POST-HOC, owner-requested repair analysis (ADR 0049); the strict exp-039 result stays the headline",
           "per_arm": per_arm, "repairs": repairs, "families": families}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    # human-readable tables
    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = ["| arm | hop | EM before | EM after | any-hit before | any-hit after | RHits@1 before | RHits@1 after |",
             "|---|---|---|---|---|---|---|---|"]
    for name in list(arms) + ["oracle"]:
        for h in (*HOPS, "all"):
            b = per_arm[name]["before"]["all"][str(h)]
            a = per_arm[name].get("after", per_arm[name]["before"])["all"][str(h)]
            lines.append(f"| {name} | {h} | {fmt(b, 'em')} | {fmt(a, 'em')} | {fmt(b, 'any_hit')} | {fmt(a, 'any_hit')} | "
                         f"{fmt(b, 'rhits1')} | {fmt(a, 'rhits1')} |")
    lines += ["", "| arm | hop | EM dev before | EM dev after | EM held-out before | EM held-out after |", "|---|---|---|---|---|---|"]
    for name in arms:
        for h in (*HOPS, "all"):
            p = per_arm[name]
            lines.append(f"| {name} | {h} | {fmt(p['before']['dev'][str(h)], 'em')} | {fmt(p['after']['dev'][str(h)], 'em')} | "
                         f"{fmt(p['before']['heldout'][str(h)], 'em')} | {fmt(p['after']['heldout'][str(h)], 'em')} |")
    lines += ["", "| family | a vs b | hop | EM a | EM b | a-only:b-only | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for stage, fam in families.items():
        for c in fam:
            if "skipped" in c:
                lines.append(f"| {stage} | {c['a']} vs {c['b']} | skipped | | | | | |")
                continue
            lines.append(f"| {stage} | {c['a']} vs {c['b']} | {c['hop']} | {c['em_a']:.3f} | {c['em_b']:.3f} | "
                         f"{c['only_a']}:{c['only_b']} | {c['mcnemar_exact_p']:.3g} | {c['holm_p']:.3g} |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(json.dumps(repairs, indent=1))


if __name__ == "__main__":
    main()
