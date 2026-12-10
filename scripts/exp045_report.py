#!/usr/bin/env python3
"""exp-045 (ADR 0051): MetaQA 1-hop fix arms A/B/C/D, per arm, hop and split.

Every arm is a strict compile-execute run directory produced by the unchanged
``scripts/run_metaqa_compile_execute.py`` (B and D with the frozen entity normaliser config).
Each item of the 750-question exp-039 set is scored with ``metaqa_arm_report.score_arm`` (EM =
exact set, any-hit, RHits@1; a failed row scores 0), and every cell is exp-043's
``exp043_report.cell`` (mean, count, seeded percentile-bootstrap 95% CI) on the same split
(``experiments/exp-043/dev_split.json``: all / dev / held-out) and hops (1, 2, 3, all).

Pre-declared family (ADR 0051, fixed before the GPU run): exact McNemar on EM for B vs A, C vs A
and D vs A at hops 1, 2, 3 = 9 tests, Holm. Secondary (also pre-declared): the same three
comparisons on all 750 items pooled, Holm m = 3. While an arm is missing (C/D before the Colab
decode) the family is incomplete: the available tests carry their uncorrected p, Holm is not
computed (``holm_p`` null, ``holm_pending`` true), and the output is labelled PARTIAL.

    python scripts/exp045_report.py --arm A=runs/exp-045/inputs/A_ce --arm B=runs/exp-045/B/ce \
        [--arm C=runs/exp-045/C/ce --arm D=runs/exp-045/D/ce] --out experiments/exp-045/metrics.json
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
from exp043_report import HOPS, cell  # noqa: E402
from metaqa_arm_report import holm, load_gold, mcnemar_exact_p, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

ARMS = ("A", "B", "C", "D")
FAMILY = (("B", "A"), ("C", "A"), ("D", "A"))
ARM_LABELS = {
    "A": "exp-043 qwen_prompted after mechanical repair (stored, reference)",
    "B": "A + frozen entity normaliser (CPU)",
    "C": "single_lookup_v1 prompt re-decode (Qwen3.5-9B 4-bit) + exp-043 frozen repair, no normaliser",
    "D": "C + frozen entity normaliser",
}


def mcnemar_cell(rows_a: Dict[str, dict], rows_b: Dict[str, dict], qs: List[str]) -> dict:
    ea = np.array([rows_a[q]["em"] for q in qs])
    eb = np.array([rows_b[q]["em"] for q in qs])
    oa, ob = int(((ea == 1) & (eb == 0)).sum()), int(((ea == 0) & (eb == 1)).sum())
    return {"n": len(qs), "em_a": float(ea.mean()), "em_b": float(eb.mean()), "difference": float(ea.mean() - eb.mean()),
            "only_a": oa, "only_b": ob, "mcnemar_exact_p": mcnemar_exact_p(oa, ob)}


def run_family(tests: List[dict], size: int, alpha: float) -> dict:
    done = [t for t in tests if "skipped" not in t]
    complete = len(done) == size
    if complete:
        for t, hp in zip(done, holm([t["mcnemar_exact_p"] for t in done])):
            t["holm_p"], t["significant_holm"] = hp, bool(hp < alpha)
    else:
        for t in done:
            t["holm_p"], t["holm_pending"] = None, True
    return {"declared_size": size, "tests_available": len(done), "complete": complete, "tests": tests}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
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
    if "A" not in dirs:
        raise SystemExit("arm A (the reference) is required")
    scored = {n: score_arm(d / sub, gold) for n, d in dirs.items()}
    for n, rows in scored.items():
        if set(rows) != set(gold):
            raise SystemExit(f"arm {n}: scored {len(rows)} items, expected the {len(gold)} eval questions")

    per_arm = {n: {"label": ARM_LABELS[n], "ce_dir": str(dirs[n]),
                   **{split: {str(h): cell(scored[n], qset(split, h), seed, iters, alpha) for h in (*HOPS, "all")}
                      for split in splits}} for n in ARMS if n in scored}

    primary, secondary = [], []
    for a, b in FAMILY:
        for h in HOPS:
            primary.append({"a": a, "b": b, "hop": h, **(mcnemar_cell(scored[a], scored[b], qset("all", h))
                                                           if a in scored else {"skipped": f"arm {a} not available"})})
        secondary.append({"a": a, "b": b, "hop": "all", **(mcnemar_cell(scored[a], scored[b], qset("all", "all"))
                                                             if a in scored else {"skipped": f"arm {a} not available"})})
    families = {"primary_per_hop": run_family(primary, 9, alpha), "secondary_pooled": run_family(secondary, 3, alpha)}
    partial = not all(n in scored for n in ARMS)

    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "evaluation_set_size": len(gold), "dev_items": len(dev), "heldout_items": len(gold) - len(dev),
           "status": ("PARTIAL: arms " + ", ".join(n for n in ARMS if n not in scored) + " pending (GPU decode)")
           if partial else "COMPLETE",
           "label": "exp-045 (ADR 0051): post-exp-043 1-hop fixes; exp-039 strict stays the headline",
           "arms_available": [n for n in ARMS if n in scored], "per_arm": per_arm, "families": families}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = [f"Status: {out['status']}", "",
             "| arm | hop | EM | any-hit | RHits@1 | EM dev | EM held-out |", "|---|---|---|---|---|---|---|"]
    for n in per_arm:
        for h in (*HOPS, "all"):
            p = per_arm[n]
            lines.append(f"| {n} | {h} | {fmt(p['all'][str(h)], 'em')} | {fmt(p['all'][str(h)], 'any_hit')} | "
                         f"{fmt(p['all'][str(h)], 'rhits1')} | {fmt(p['dev'][str(h)], 'em')} | {fmt(p['heldout'][str(h)], 'em')} |")
    lines += ["", "| family | a vs b | hop | EM a | EM b | a-only:b-only | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for fam, f in families.items():
        for t in f["tests"]:
            if "skipped" in t:
                lines.append(f"| {fam} | {t['a']} vs {t['b']} | {t['hop']} | pending | | | | |")
                continue
            hp = "pending" if t["holm_p"] is None else f"{t['holm_p']:.3g}"
            lines.append(f"| {fam} | {t['a']} vs {t['b']} | {t['hop']} | {t['em_a']:.3f} | {t['em_b']:.3f} | "
                         f"{t['only_a']}:{t['only_b']} | {t['mcnemar_exact_p']:.3g} | {hp} |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
