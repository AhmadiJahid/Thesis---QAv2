#!/usr/bin/env python3
"""exp-046 (ADR 0052): compiler-coverage arms on stored MetaQA predictions, per arm, hop and split.

Every arm is a strict compile-execute run directory of ``scripts/run_metaqa_compile_execute.py``.
Inputs (no fix): A = exp-043 qwen_prompted after repair, C = exp-045 arm C, D = exp-045 arm D (C's
predictions + the frozen entity normaliser) - their stored exp-043/exp-045 runs, which the flag-off
code reproduces byte for byte. Fixes: +T (train-derived templates), +R (relation classifier
fallback), +TR (T, then R). The oracle (gold-like decompositions, exp-039/043) is reported as the
ceiling and is in no test.

Cells: ``exp043_report.cell`` (EM, any-hit, RHits@1, compiled, executed; seeded percentile
bootstrap 95% CI) on all / dev / held-out (``experiments/exp-043/dev_split.json``) x hop 1/2/3/all.

Pre-declared (ADR 0052, before any run on the 750): PRIMARY family = exact McNemar on EM, each of
the nine fixed arms vs its own input, at hops 1, 2, 3 = 27 tests, Holm. SECONDARY = the same nine
comparisons pooled over the 750, Holm m = 9.

    python scripts/exp046_report.py --arm A=DIR --arm A+T=DIR ... --oracle DIR --out experiments/exp-046/metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp043_dev_split import eval_questions, load_dev_questions  # noqa: E402
from exp043_report import HOPS, cell  # noqa: E402
from exp045_report import mcnemar_cell, run_family  # noqa: E402
from metaqa_arm_report import load_gold, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

INPUTS = ("A", "C", "D")
FIXES = ("T", "R", "TR")
ARMS = tuple(INPUTS) + tuple(f"{i}+{f}" for i in INPUTS for f in FIXES)
FAMILY = tuple((f"{i}+{f}", i) for i in INPUTS for f in FIXES)
LABELS = {
    "A": "exp-043 qwen_prompted after mechanical repair (stored strict run)",
    "C": "exp-045 arm C: single_lookup_v1 re-decode + exp-043 repair (stored strict run)",
    "D": "exp-045 arm D: C + frozen entity normaliser (stored run)",
    "T": "train-derived step templates (fallback)", "R": "relation classifier (fallback)",
    "TR": "templates, then relation classifier (fallback)",
}


def label(arm: str) -> str:
    if "+" not in arm:
        return LABELS[arm]
    i, f = arm.split("+")
    return f"{i} + {LABELS[f]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--dev-split", type=Path, default=_REPO_ROOT / "experiments/exp-043/dev_split.json")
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

    dirs: Dict[str, Path] = {}
    for spec in args.arm:
        name, d = spec.split("=", 1)
        if name not in ARMS:
            raise SystemExit(f"unknown arm {name!r}; arms are {ARMS}")
        dirs[name] = Path(d)
    missing = [a for a in ARMS if a not in dirs]
    if missing:
        raise SystemExit(f"every declared arm is required; missing {missing}")
    dirs["oracle"] = args.oracle
    scored = {n: score_arm(d / sub, gold) for n, d in dirs.items()}
    for n, rows in scored.items():
        if set(rows) != set(gold):
            raise SystemExit(f"arm {n}: scored {len(rows)} items, expected {len(gold)}")

    def fallback_summary(d: Path) -> dict:
        m = json.loads((d / "metaqa_e2e_metrics.json").read_text(encoding="utf-8"))
        cov = m.get("compile_execute_coverage") or m.get("coverage") or {}
        return cov.get("step_fallback") or m.get("step_fallback") or {}

    per_arm = {}
    for n in (*ARMS, "oracle"):
        per_arm[n] = {"label": "oracle: gold-like decompositions (ceiling, in no test)" if n == "oracle" else label(n),
                      "ce_dir": str(dirs[n]),
                      **{split: {str(h): cell(scored[n], qset(split, h), seed, iters, alpha) for h in (*HOPS, "all")}
                         for split in splits}}
        if n not in INPUTS and n != "oracle":
            per_arm[n]["step_fallback"] = fallback_summary(dirs[n])
            # items whose EM changed against the input: lost must be 0 (only failed steps are touched)
            base = n.split("+")[0]
            per_arm[n]["em_gained_vs_input"] = sum(scored[n][q]["em"] > scored[base][q]["em"] for q in gold)
            per_arm[n]["em_lost_vs_input"] = sum(scored[n][q]["em"] < scored[base][q]["em"] for q in gold)

    primary = [{"a": a, "b": b, "hop": h, **mcnemar_cell(scored[a], scored[b], qset("all", h))} for a, b in FAMILY for h in HOPS]
    secondary = [{"a": a, "b": b, "hop": "all", **mcnemar_cell(scored[a], scored[b], qset("all", "all"))} for a, b in FAMILY]
    families = {"primary_per_hop": run_family(primary, len(FAMILY) * len(HOPS), alpha),
                "secondary_pooled": run_family(secondary, len(FAMILY), alpha)}

    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "evaluation_set_size": len(gold), "dev_items": len(dev), "heldout_items": len(gold) - len(dev),
           "label": "exp-046 (ADR 0052): post-hoc compiler-coverage fixes on stored predictions; exp-039 strict stays the headline",
           "per_arm": per_arm, "families": families}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def em(n: str, split: str, h) -> str:
        c = per_arm[n][split][str(h)]["em"]
        return f"{c['mean']:.3f} ({c['count']})"
    lines = ["Strict EM (count). Dev = exp-043 dev split (83/hop), held-out = the other 167/hop.", "",
             "| arm | EM 1-hop | EM 2-hop | EM 3-hop | EM all [95% CI] | compiled 1-hop | EM all dev | EM all held-out | gained / lost vs input |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in (*ARMS, "oracle"):
        a = per_arm[n]["all"]["all"]["em"]
        gl = f"{per_arm[n]['em_gained_vs_input']} / {per_arm[n]['em_lost_vs_input']}" if "em_gained_vs_input" in per_arm[n] else ""
        lines.append(f"| {n} | {em(n, 'all', 1)} | {em(n, 'all', 2)} | {em(n, 'all', 3)} | "
                     f"{a['mean']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
                     f"{per_arm[n]['all']['1']['compiled']['count']} | {em(n, 'dev', 'all')} | {em(n, 'heldout', 'all')} | {gl} |")
    lines += ["", "| arm | 1-hop dev | 1-hop held-out |", "|---|---|---|"]
    for n in (*ARMS, "oracle"):
        lines.append(f"| {n} | {em(n, 'dev', 1)} | {em(n, 'heldout', 1)} |")
    lines += ["", "| family | arm vs input | hop | EM arm | EM input | arm-only:input-only | p | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
    for fam, f in families.items():
        for t in f["tests"]:
            lines.append(f"| {fam} | {t['a']} vs {t['b']} | {t['hop']} | {t['em_a']:.3f} | {t['em_b']:.3f} | "
                         f"{t['only_a']}:{t['only_b']} | {t['mcnemar_exact_p']:.3g} | {t['holm_p']:.3g} |")
    lines += ["", "| arm | fallback steps by source (compiled items) | items with a fallback step |", "|---|---|---|"]
    for n in ARMS:
        if n in INPUTS:
            continue
        sf = per_arm[n].get("step_fallback", {})
        lines.append(f"| {n} | {sf.get('steps_by_source')} | {sf.get('items_with_fallback_steps')} |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
