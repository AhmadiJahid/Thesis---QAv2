#!/usr/bin/env python3
"""exp-048 (ADR 0054): do the MetaQA pipeline and its frozen fixes hold on MetaQA's NTM paraphrases?

Every NTM arm is a strict compile-execute run directory of the unchanged
``scripts/run_metaqa_compile_execute.py`` on the NTM paraphrases of exp-039's eval250 items
(``configs/exp048_report.json``): ``raw`` (exp-039's qwen_prompted decode settings on the NTM wording),
``repaired`` (+ exp-043's frozen repair), ``repaired_norm`` (+ exp-045's frozen normaliser),
``exp046_t`` / ``exp046_r`` / ``exp046_tr`` (``repaired`` + exp-046's frozen T, R, TR) and ``oracle``.

- Per arm x hop (1, 2, 3, all): EM, any-hit, RHits@1, compiled, executed with seeded bootstrap CIs.
- **Primary** (ADR 0054 item 6): exp-047's family machinery unchanged (``exp047_report.build_family``):
  one exact McNemar test per (fix, hop) whose eval250 gain is non-zero, Holm; replicated = same sign as
  on eval250 and Holm p < alpha.
- **Secondary, descriptive, uncorrected** (ADR 0054 item 7):
  (a) NTM vs vanilla on the same items: each NTM arm against the stored eval250 arm of the same stage
      (``--vanilla-arm``), item i of a hop paired with item i (both sets are in the manifest's line
      order; the gold answer sets must agree pair by pair). The pre-declared comparison is ``raw``
      (exp-039); the other stages are reported beside it. Each stored arm is refused unless its dumps
      hash to the pins in the config and reproduce the committed eval250 EM counts.
  (b) T vs R: each fix's NTM gain beside its eval250 gain per hop, and exact McNemar exp046_r vs
      exp046_t on the NTM set.
  (c) Wording strata (``experiments/exp-048/wording_strata.json``, fixed before the decode): per
      stratum x hop, EM of every arm and every fix's gain.

    python scripts/exp048_report.py --arm raw=runs/exp-048/raw/ce ... \
        --vanilla-arm raw=runs/exp-048/vanilla/raw ... --out experiments/exp-048/metrics.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp043_report import HOPS, cell  # noqa: E402
from exp047_report import ARMS, build_family, dig, paired_test  # noqa: E402
from metaqa_arm_report import load_gold, mcnemar_exact_p, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

STRATA = ("unchanged", "changed_train_wording", "changed_new_wording")
DUMPS = ("success.json", "compile_fail.json", "exec_fail.json")


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def gold_in_order(gold: Dict[str, tuple]) -> Dict[int, List[str]]:
    """load_gold keeps file order per hop; -> {hop: [question, ...]} in that order."""
    out: Dict[int, List[str]] = {h: [] for h in HOPS}
    for q, (h, _) in gold.items():
        out[h].append(q)
    return out


def pair_items(ntm_gold: Dict[str, tuple], van_gold: Dict[str, tuple]) -> Dict[str, str]:
    """NTM question -> its vanilla question (same hop, same position). Refuses unless the gold answer
    sets agree on every pair (the builder guarantees it; this re-checks the files on disk)."""
    a, b = gold_in_order(ntm_gold), gold_in_order(van_gold)
    pairs: Dict[str, str] = {}
    for h in HOPS:
        if len(a[h]) != len(b[h]):
            raise SystemExit(f"hop {h}: {len(a[h])} NTM items vs {len(b[h])} eval250 items")
        for qn, qv in zip(a[h], b[h]):
            if ntm_gold[qn][1] != van_gold[qv][1]:
                raise SystemExit(f"hop {h}: NTM item {qn!r} and eval250 item {qv!r} have different gold answers")
            pairs[qn] = qv
    return pairs


def check_vanilla_arm(name: str, d: Path, pin: dict, ref: dict, scored: Dict[str, dict], qset_van) -> None:
    """The stored eval250 dumps must hash to the pins and reproduce the committed per-hop EM counts."""
    for f in DUMPS:
        got = sha256_lf(d / f)
        if got != pin["analysis_sha256_lf"][f]:
            raise SystemExit(f"vanilla arm {name}: {d / f} sha256 (LF) {got} != pinned {pin['analysis_sha256_lf'][f]}")
    m = json.loads((_REPO_ROOT / ref["metrics"]).read_text(encoding="utf-8"))
    for h in HOPS:
        want = int(dig(m, ref["path"])[str(h)]["em"]["count"])
        have = int(sum(scored[q]["em"] for q in qset_van(h)))
        if want != have:
            raise SystemExit(f"vanilla arm {name}: hop {h} EM count {have} != committed {want} ({ref['metrics']})")


def paired_ntm_vs_vanilla(ntm_rows: Dict[str, dict], van_rows: Dict[str, dict], pairs: Dict[str, str],
                          qs: List[str], seed: int, iters: int, alpha: float) -> dict:
    """paired_test with a = NTM, b = vanilla, on the vanilla rows re-keyed by their NTM question."""
    van_by_ntm = {q: van_rows[pairs[q]] for q in qs}
    r = paired_test(ntm_rows, van_by_ntm, qs, seed, iters, alpha)
    return {"n": r["n"], "em_ntm": r["em_a"], "em_vanilla": r["em_b"], "diff": r["gain"], "diff_count": r["gain_count"],
            "ntm_only": r["only_a"], "vanilla_only": r["only_b"], "mcnemar_exact_p": r["mcnemar_exact_p"],
            "diff_ci95_paired_bootstrap": r["gain_ci95_paired_bootstrap"]}


def t_vs_r(cfg: dict, family: dict, scored: Dict[str, dict], qset) -> dict:
    t, r = cfg["t"], cfg["r"]
    rows = family["tests"] + family["outside_family_eval250_gain_zero"]
    out: dict = {"per_hop": {}}
    for h in HOPS:
        rec = {}
        for name, arm in (("T", t), ("R", r)):
            row = next((x for x in rows if x["a"] == arm and x["hop"] == h and "skipped" not in x), None)
            if row is None:
                rec[name] = None
                continue
            e = row["eval250"]["gain_count"]
            rec[name] = {"eval250_gain_count": e, "ntm_gain_count": row["gain_count"],
                         "ntm_over_eval250": (row["gain_count"] / e) if e else None}
        if t in scored and r in scored:
            qs = qset(h)
            er = np.array([scored[r][q]["em"] for q in qs])
            et = np.array([scored[t][q]["em"] for q in qs])
            ro, to = int(((er == 1) & (et == 0)).sum()), int(((er == 0) & (et == 1)).sum())
            rec["r_vs_t_on_ntm"] = {"r_only": ro, "t_only": to, "mcnemar_exact_p": mcnemar_exact_p(ro, to)}
        out["per_hop"][str(h)] = rec
    return out


def strata_tables(strata: Dict[str, List[str]], fixes: List[dict], scored: Dict[str, dict],
                  van_scored: Dict[str, dict], pairs: Dict[str, str], qset) -> dict:
    """Per stratum x hop (and all hops): n, EM count of every NTM arm (and of each vanilla arm on the same
    items), and every ready fix's gain count with its a-only:b-only split. Descriptive."""
    label = {}
    for h in HOPS:
        qs = qset(h)
        if len(strata[str(h)]) != len(qs):
            raise SystemExit(f"strata file: hop {h} has {len(strata[str(h)])} labels for {len(qs)} items")
        label.update(dict(zip(qs, strata[str(h)])))
    out: dict = {}
    for s in STRATA:
        out[s] = {}
        for h in (*HOPS, "all"):
            qs = [q for q in qset(h) if label[q] == s]
            rec: dict = {"n": len(qs),
                         "em_count_ntm": {a: int(sum(scored[a][q]["em"] for q in qs)) for a in ARMS if a in scored},
                         "em_count_vanilla": {a: int(sum(van_scored[a][pairs[q]]["em"] for q in qs))
                                              for a in ARMS if a in van_scored},
                         "fix_gain_ntm": {}}
            for fx in fixes:
                if fx["status"] != "ready" or fx["a"] not in scored or fx["b"] not in scored:
                    continue
                oa = sum(1 for q in qs if scored[fx["a"]][q]["em"] == 1 and scored[fx["b"]][q]["em"] == 0)
                ob = sum(1 for q in qs if scored[fx["a"]][q]["em"] == 0 and scored[fx["b"]][q]["em"] == 1)
                rec["fix_gain_ntm"][fx["name"]] = {"gain_count": oa - ob, "only_a": oa, "only_b": ob}
            out[s][str(h)] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
    ap.add_argument("--vanilla-arm", action="append", default=[], metavar="NAME=ANALYSIS_DIR")
    ap.add_argument("--config", default="exp048_report.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths["data_root_resolved"])
    seed, iters, alpha = int(require(cfg, "seed")), int(require(cfg, "bootstrap_iterations")), float(require(cfg, "alpha"))
    sub = require(cfg, "analysis_subdir")
    gold = load_gold(paths, cfg, data_root)
    if len(gold) != int(require(cfg, "expected_items")):
        raise SystemExit(f"NTM set holds {len(gold)} questions, expected {cfg['expected_items']}")
    van_cfg = {**cfg, **{k: v for k, v in require(cfg, "eval250_gold").items() if not k.startswith("_")}}
    van_gold = load_gold(paths, van_cfg, data_root)
    pairs = pair_items(gold, van_gold)

    def qset(hop) -> List[str]:   # NTM questions of a hop, in file (= manifest) order
        return [q for q in gold if hop == "all" or gold[q][0] == hop]

    def qset_van(hop) -> List[str]:
        return [q for q in van_gold if hop == "all" or van_gold[q][0] == hop]

    def parse(specs: List[str], what: str) -> Dict[str, Path]:
        out = {}
        for spec in specs:
            name, d = spec.split("=", 1)
            if name not in ARMS:
                raise SystemExit(f"unknown {what} {name!r}; arms are {ARMS}")
            out[name] = Path(d)
        return out

    dirs, van_dirs = parse(args.arm, "arm"), parse(args.vanilla_arm, "vanilla arm")
    scored = {n: score_arm(d / sub, gold) for n, d in dirs.items()}   # score_arm refuses a different item set
    van_scored = {}
    for n, d in van_dirs.items():
        van_scored[n] = score_arm(d, van_gold)
        check_vanilla_arm(n, d, cfg["vanilla_arms"][n], cfg["descriptive_arms"][n], van_scored[n], qset_van)

    per_arm = {n: {"ce_dir": str(dirs[n]).replace("\\", "/"),
                   **{str(h): cell(scored[n], qset(h), seed, iters, alpha) for h in (*HOPS, "all")}}
               for n in ARMS if n in scored}
    family = build_family(require(cfg, "fixes"), scored, qset, seed, iters, alpha)

    levels = {}
    for n, ref in cfg["descriptive_arms"].items():
        if n.startswith("_") or n not in scored:
            continue
        m = json.loads((_REPO_ROOT / ref["metrics"]).read_text(encoding="utf-8"))
        levels[n] = {str(h): {"eval250_em": dig(m, ref["path"])[str(h)]["em"]["mean"],
                              "ntm_em": per_arm[n][str(h)]["em"]["mean"]} for h in (*HOPS, "all")}

    vs_vanilla = {n: {str(h): paired_ntm_vs_vanilla(scored[n], van_scored[n], pairs, qset(h), seed, iters, alpha)
                      for h in (*HOPS, "all")}
                  for n in ARMS if n in scored and n in van_scored}
    strata = json.loads((_REPO_ROOT / require(cfg, "strata_file")).read_text(encoding="utf-8"))
    strata_out = strata_tables({h: strata["hops"][h]["strata"] for h in ("1", "2", "3")}, require(cfg, "fixes"),
                               scored, van_scored, pairs, qset)
    tr = t_vs_r(cfg["t_vs_r"], family, scored, qset)

    status = "COMPLETE" if family["complete"] else "PARTIAL: " + "; ".join(family["pending"] or ["arms missing"])
    prim = cfg["primary_vanilla_comparison_arm"]
    missing_van = [n for n in scored if n not in van_scored]
    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "evaluation_set": "ntm250 = NTM paraphrases of eval250's 750 items "
                                             "(experiments/exp-048/eval_set_manifest.json)",
           "evaluation_set_size": len(gold), "status": status,
           "secondary_status": "COMPLETE" if not missing_van else f"vanilla arm(s) {missing_van} not given",
           "label": "exp-048 (ADR 0054): the frozen MetaQA fixes on MetaQA's NTM paraphrases of eval250",
           "arms_available": [n for n in ARMS if n in scored], "vanilla_arms_available": [n for n in ARMS if n in van_scored],
           "per_arm": per_arm, "primary_family": family,
           "secondary_ntm_vs_vanilla_paired": {"predeclared_arm": prim, "uncorrected": True, "per_arm": vs_vanilla},
           "secondary_t_vs_r": tr, "secondary_wording_strata": strata_out,
           "levels_ntm_vs_eval250_descriptive": levels}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = [f"Status: {status} | secondary: {out['secondary_status']}", "",
             "| arm | hop | EM | any-hit | RHits@1 | compiled | executed |", "|---|---|---|---|---|---|---|"]
    for n, p in per_arm.items():
        for h in (*HOPS, "all"):
            c = p[str(h)]
            lines.append(f"| {n} | {h} | {fmt(c, 'em')} | {fmt(c, 'any_hit')} | {fmt(c, 'rhits1')} | "
                         f"{c['compiled']['count']} | {c['executed']['count']} |")
    lines += ["", "Primary: | fix | hop | eval250 gain | NTM gain [paired 95% CI] | a-only:b-only | p | Holm p | verdict |",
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
    lines += ["", "Secondary (descriptive, uncorrected): NTM vs vanilla on the same items "
              f"(pre-declared: {prim}) | arm | hop | EM NTM | EM vanilla | NTM-only:vanilla-only | p | diff [paired 95% CI] |",
              "|---|---|---|---|---|---|---|"]
    for n, per in vs_vanilla.items():
        for h in (*HOPS, "all"):
            v = per[str(h)]
            ci = v["diff_ci95_paired_bootstrap"]
            lines.append(f"| {n} | {h} | {v['em_ntm']:.3f} | {v['em_vanilla']:.3f} | {v['ntm_only']}:{v['vanilla_only']} | "
                         f"{v['mcnemar_exact_p']:.3g} | {v['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    lines += ["", "Secondary: T vs R | hop | T eval250 -> NTM gain | R eval250 -> NTM gain | R-only:T-only on NTM | p |",
              "|---|---|---|---|---|"]
    for h in HOPS:
        rec = tr["per_hop"][str(h)]
        def g(x):
            return "n/a" if x is None else f"{x['eval250_gain_count']:+d} -> {x['ntm_gain_count']:+d}"
        rt = rec.get("r_vs_t_on_ntm")
        lines.append(f"| {h} | {g(rec['T'])} | {g(rec['R'])} | "
                     + (f"{rt['r_only']}:{rt['t_only']} | {rt['mcnemar_exact_p']:.3g} |" if rt else "n/a | |"))
    lines += ["", "Secondary: wording strata (EM counts NTM / vanilla; fix gains on NTM) | stratum | hop | n | EM NTM | "
              "EM vanilla | fix gains |", "|---|---|---|---|---|---|"]
    for s in STRATA:
        for h in (*HOPS, "all"):
            r = strata_out[s][str(h)]
            lines.append(f"| {s} | {h} | {r['n']} | " + ", ".join(f"{a} {c}" for a, c in r["em_count_ntm"].items())
                         + " | " + ", ".join(f"{a} {c}" for a, c in r["em_count_vanilla"].items()) + " | "
                         + ", ".join(f"{f} {v['gain_count']:+d}" for f, v in r["fix_gain_ntm"].items()) + " |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
