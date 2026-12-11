#!/usr/bin/env python3
"""exp-047 (ADR 0053): do the frozen MetaQA fixes' per-hop gains on eval250 replicate on a fresh sample?

Every arm is a strict compile-execute run directory of the unchanged
``scripts/run_metaqa_compile_execute.py`` on the fresh 250/hop set (``configs/exp047_report.json``):
``raw`` (exp-039's qwen_prompted decode settings on the fresh set), ``repaired`` (+ exp-043's frozen
repair), ``repaired_norm`` (+ exp-045's frozen normaliser), ``exp046_t`` / ``exp046_r`` / ``exp046_tr``
(``repaired`` + exp-046's frozen T, R, TR: the fresh-set analogue of exp-046's A+T, A+R, A+TR) and
``oracle`` (gold-like decompositions: the fresh set's KB ceiling, descriptive).

- Per arm x hop (1, 2, 3, all): EM, any-hit, RHits@1, compiled, executed, each with a seeded
  percentile-bootstrap 95% CI (``exp043_report.cell``).
- Per fix x hop: the fresh-set gain (arm a - arm b, paired on the same 250 items) with an exact
  McNemar p and a paired-bootstrap 95% CI of the EM difference, beside the eval250 gain read from the
  committed metrics file the config names. ``same_sign`` compares the two signs.
- Primary family (pre-declared, ADR 0053 item 5): the McNemar tests of every (fix, hop) whose eval250
  gain is non-zero, Holm. A cell **replicates** when its fresh gain has the eval250 gain's sign and its
  Holm p < alpha; "same sign, not significant" is reported as such. A cell whose eval250 gain is 0 is
  reported outside the family. While a fix is ``pending`` (or its arms are missing) the family is
  incomplete: no Holm value is reported and the output is labelled PARTIAL.

    python scripts/exp047_report.py --arm raw=runs/exp-047/raw/ce --arm repaired=runs/exp-047/repaired/ce \
        --arm repaired_norm=runs/exp-047/repaired_norm/ce [--arm exp046_t=...] [--arm exp046_r=...] \
        [--arm exp046_tr=...] [--arm oracle=...] \
        --out experiments/exp-047/metrics.json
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

from exp043_report import HOPS, cell  # noqa: E402
from metaqa_arm_report import boot_ci, holm, load_gold, mcnemar_exact_p, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

ARMS = ("raw", "repaired", "repaired_norm", "exp046_t", "exp046_r", "exp046_tr", "oracle")
FIX_STATUSES = ("ready", "pending", "not_merged")


def dig(obj: dict, path: List[str]) -> dict:
    for k in path:
        obj = obj[k]
    return obj


def eval250_gain(ref: dict, hop) -> dict:
    """EM counts of the fix's two arms on eval250 (from the committed metrics file), and their difference."""
    m = json.loads((_REPO_ROOT / ref["metrics"]).read_text(encoding="utf-8"))
    a, b = dig(m, ref["a_path"])[str(hop)], dig(m, ref["b_path"])[str(hop)]
    if a["n"] != b["n"]:
        raise SystemExit(f"{ref['metrics']}: arm n differ at hop {hop}")
    ca, cb = int(a["em"]["count"]), int(b["em"]["count"])
    return {"n": a["n"], "em_count_a": ca, "em_count_b": cb, "gain_count": ca - cb, "gain": (ca - cb) / a["n"]}


def paired_test(rows_a: Dict[str, dict], rows_b: Dict[str, dict], qs: List[str], seed: int, iters: int,
                alpha: float) -> dict:
    ea = np.array([rows_a[q]["em"] for q in qs])
    eb = np.array([rows_b[q]["em"] for q in qs])
    oa, ob = int(((ea == 1) & (eb == 0)).sum()), int(((ea == 0) & (eb == 1)).sum())
    return {"n": len(qs), "em_a": float(ea.mean()), "em_b": float(eb.mean()), "gain": float(ea.mean() - eb.mean()),
            "gain_count": int(ea.sum() - eb.sum()), "only_a": oa, "only_b": ob,
            "mcnemar_exact_p": mcnemar_exact_p(oa, ob),
            "gain_ci95_paired_bootstrap": boot_ci(ea - eb, np.random.default_rng(seed), iters, alpha)}


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def build_family(fixes: List[dict], scored: Dict[str, dict], qset, seed: int, iters: int, alpha: float) -> dict:
    """Every (fix, hop) test plus the pooled descriptive rows; Holm only when the family is complete."""
    tests, outside, pooled, pending = [], [], [], []
    for fx in fixes:
        st = fx["status"]
        if st not in FIX_STATUSES:
            raise SystemExit(f"fix {fx['name']}: status {st!r} not in {FIX_STATUSES}")
        if st == "not_merged":
            continue
        if st == "pending":
            pending.append(f"{fx['name']} (status pending)")
            continue
        missing = [x for x in (fx["a"], fx["b"]) if x not in scored]
        for h in HOPS:
            ref = eval250_gain(fx["eval250_reference"], h)
            row = {"fix": fx["name"], "a": fx["a"], "b": fx["b"], "hop": h, "eval250": ref}
            if missing:
                row["skipped"] = f"arm(s) {missing} not available"
            else:
                row.update(paired_test(scored[fx["a"]], scored[fx["b"]], qset(h), seed, iters, alpha))
                row["same_sign"] = sign(row["gain"]) == sign(ref["gain_count"])
            (tests if ref["gain_count"] != 0 else outside).append(row)
        if missing:
            pending.append(f"{fx['name']} (arms {missing} missing)")
        else:
            pooled.append({"fix": fx["name"], "a": fx["a"], "b": fx["b"], "hop": "all",
                           **paired_test(scored[fx["a"]], scored[fx["b"]], qset("all"), seed, iters, alpha)})
    complete = not pending and all("skipped" not in t for t in tests)
    if complete:
        for t, hp in zip(tests, holm([t["mcnemar_exact_p"] for t in tests])):
            t["holm_p"] = hp
            t["significant_holm"] = bool(hp < alpha)
            t["replicated"] = bool(t["same_sign"] and hp < alpha)
            t["verdict"] = ("replicated" if t["replicated"] else
                            "same sign, not significant" if t["same_sign"] else "opposite sign or zero")
    else:
        for t in tests:
            t["holm_p"], t["holm_pending"] = None, True
    for t in outside:
        t["note"] = "eval250 gain is 0 at this hop: no sign to replicate; reported outside the family"
    return {"family_size": len(tests), "complete": complete, "pending": pending, "tests": tests,
            "outside_family_eval250_gain_zero": outside, "pooled_descriptive": pooled}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
    ap.add_argument("--config", default="exp047_report.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    seed, iters, alpha = int(require(cfg, "seed")), int(require(cfg, "bootstrap_iterations")), float(require(cfg, "alpha"))
    sub = require(cfg, "analysis_subdir")
    gold = load_gold(paths, cfg, Path(paths["data_root_resolved"]))
    if len(gold) != int(require(cfg, "expected_items")):
        raise SystemExit(f"fresh set holds {len(gold)} questions, expected {cfg['expected_items']}")

    def qset(hop) -> List[str]:
        return sorted(q for q in gold if hop == "all" or gold[q][0] == hop)

    dirs: Dict[str, Path] = {}
    for spec in args.arm:
        name, d = spec.split("=", 1)
        if name not in ARMS:
            raise SystemExit(f"unknown arm {name!r}; arms are {ARMS}")
        dirs[name] = Path(d)
    scored = {n: score_arm(d / sub, gold) for n, d in dirs.items()}   # score_arm refuses a different item set

    per_arm = {n: {"ce_dir": str(dirs[n]).replace("\\", "/"),
                   **{str(h): cell(scored[n], qset(h), seed, iters, alpha) for h in (*HOPS, "all")}}
               for n in ARMS if n in scored}
    levels = {}
    for n, ref in cfg.get("descriptive_arms", {}).items():
        if n.startswith("_") or n not in scored:
            continue
        m = json.loads((_REPO_ROOT / ref["metrics"]).read_text(encoding="utf-8"))
        levels[n] = {str(h): {"eval250_em": dig(m, ref["path"])[str(h)]["em"]["mean"],
                              "fresh_em": per_arm[n][str(h)]["em"]["mean"]} for h in (*HOPS, "all")}
    family = build_family(require(cfg, "fixes"), scored, qset, seed, iters, alpha)

    status = "COMPLETE" if family["complete"] else "PARTIAL: " + "; ".join(family["pending"] or ["arms missing"])
    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "evaluation_set": "fresh250 (experiments/exp-047/eval_set_manifest.json)",
           "evaluation_set_size": len(gold), "status": status,
           "label": "exp-047 (ADR 0053): generalisation check of the frozen MetaQA fixes on a fresh sample",
           "arms_available": [n for n in ARMS if n in scored], "per_arm": per_arm,
           "levels_fresh_vs_eval250_descriptive": levels, "primary_family": family}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = [f"Status: {status}", "", "| arm | hop | EM | any-hit | RHits@1 | compiled | executed |",
             "|---|---|---|---|---|---|---|"]
    for n, p in per_arm.items():
        for h in (*HOPS, "all"):
            c = p[str(h)]
            lines.append(f"| {n} | {h} | {fmt(c, 'em')} | {fmt(c, 'any_hit')} | {fmt(c, 'rhits1')} | "
                         f"{c['compiled']['count']} | {c['executed']['count']} |")
    lines += ["", "| fix | hop | eval250 gain | fresh gain [paired 95% CI] | a-only:b-only | p | Holm p | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for t in family["tests"] + family["outside_family_eval250_gain_zero"]:
        e = f"{t['eval250']['gain_count']:+d}/{t['eval250']['n']}"
        if "skipped" in t:
            lines.append(f"| {t['fix']} | {t['hop']} | {e} | pending | | | | |")
            continue
        ci = t["gain_ci95_paired_bootstrap"]
        hp = "outside family" if "note" in t else ("pending" if t["holm_p"] is None else f"{t['holm_p']:.3g}")
        lines.append(f"| {t['fix']} | {t['hop']} | {e} | {t['gain_count']:+d}/{t['n']} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                     f"{t['only_a']}:{t['only_b']} | {t['mcnemar_exact_p']:.3g} | {hp} | {t.get('verdict', '')} |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
