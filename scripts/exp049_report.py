#!/usr/bin/env python3
"""exp-049 (ADR 0055): does a train-only, paraphrase-aware few-shot pool (pool') change strict EM?

Arms (strict compile-execute run dirs of the unchanged ``scripts/run_metaqa_compile_execute.py``):
``ntm_<stage>`` = the NTM paraphrases of eval250 decoded with pool'; ``van_<stage>`` = vanilla eval250
decoded with pool' (the vanilla check). Stages: ``raw``, ``repaired`` (+ exp-043's frozen repair),
``exp046_r`` (repaired + exp-046's frozen R). Baselines (``--baseline``): the stored per-item dumps of the
same stage decoded with the vanilla pool - exp-048's NTM arms, and exp-039 / exp-043 / exp-046 A+R on
eval250 - each refused unless it hashes to its pin and reproduces its committed per-hop EM counts.

- Per arm x hop (1, 2, 3, all): EM, any-hit, RHits@1, compiled, executed with seeded bootstrap CIs.
- **Primary** (ADR 0055 item 6): per stage x hop, exact two-sided McNemar on EM, ntm_<stage> vs exp-048's
  ntm_<stage>, paired item by item; Holm over the 9 tests. Verdict: "pool' higher" / "pool' lower" when
  Holm p < alpha, else "no significant difference".
- **Secondary, descriptive, uncorrected**: (a) vanilla check van_<stage> vs the stored eval250 arm (same
  paired test); (b) exp-048's wording strata: per stratum x hop, EM counts of pool' and exp-048 on NTM and
  the pool' gain split; (c) the paraphrase gap: gap = EM(eval250, vanilla pool) - EM(NTM, vanilla pool),
  closed = EM(NTM, pool') - EM(NTM, vanilla pool), per stage x hop, as counts; (d) the decode-reproducibility
  control (``--retrieval-preview``): on the items whose whole prompt is identical under both pools, the raw
  arm's discordant pairs against its baseline (NTM: same environment as exp-048, so expected 0 if the greedy
  decode is reproducible; eval250: exp-039 decoded on Colab's own Python, so this bounds environment drift).

    python scripts/exp049_report.py --arm ntm_raw=runs/exp-049/ntm/raw/ce ... \
        --baseline ntm_raw=runs/exp-049/baseline/ntm_raw/analysis ... --out experiments/exp-049/metrics.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp043_report import HOPS, cell  # noqa: E402
from exp047_report import dig, paired_test  # noqa: E402
from metaqa_arm_report import holm, load_gold, score_arm  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require  # noqa: E402

STRATA = ("unchanged", "changed_train_wording", "changed_new_wording")
DUMPS = ("success.json", "compile_fail.json", "exec_fail.json")
SETS = ("ntm", "van")


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def arm_names(stages: List[str]) -> List[str]:
    return [f"{s}_{st}" for s in SETS for st in stages]


def check_baseline(name: str, d: Path, pin: dict, scored: Dict[str, dict], qset) -> None:
    """Stored dumps must hash to the pins and reproduce the committed per-hop EM counts."""
    for f in DUMPS:
        got = sha256_lf(d / f)
        if got != pin["analysis_sha256_lf"][f]:
            raise SystemExit(f"baseline {name}: {d / f} sha256 (LF) {got} != pinned {pin['analysis_sha256_lf'][f]}")
    m = json.loads((_REPO_ROOT / pin["metrics"]).read_text(encoding="utf-8"))
    for h in HOPS:
        want = int(dig(m, pin["path"])[str(h)]["em"]["count"])
        have = int(sum(scored[q]["em"] for q in qset(h)))
        if want != have:
            raise SystemExit(f"baseline {name}: hop {h} EM count {have} != committed {want} ({pin['metrics']})")


def verdict(t: dict, alpha: float) -> str:
    if t["holm_p"] >= alpha:
        return "no significant difference"
    return "pool' higher" if t["gain_count"] > 0 else "pool' lower"


def primary_family(stages: List[str], scored: Dict[str, dict], base: Dict[str, dict], qset, seed: int, iters: int,
                   alpha: float) -> dict:
    tests, pending = [], []
    for st in stages:
        a = f"ntm_{st}"
        for h in HOPS:
            row = {"stage": st, "hop": h, "a": a + " (pool')", "b": a + " (exp-048, vanilla pool)"}
            if a not in scored or a not in base:
                row["skipped"] = "arm or baseline not available"
                pending.append(f"{a} hop {h}")
            else:
                row.update(paired_test(scored[a], base[a], qset("ntm", h), seed, iters, alpha))
            tests.append(row)
    complete = not pending
    if complete:
        for t, hp in zip(tests, holm([t["mcnemar_exact_p"] for t in tests])):
            t["holm_p"] = hp
            t["significant_holm"] = bool(hp < alpha)
            t["verdict"] = verdict(t, alpha)
    else:
        for t in tests:
            t["holm_p"], t["holm_pending"] = None, True
    return {"family_size": len(tests), "complete": complete, "pending": pending, "tests": tests}


def secondary_paired(prefix: str, stages: List[str], scored, base, qset, seed, iters, alpha) -> dict:
    out = {}
    for st in stages:
        a = f"{prefix}_{st}"
        if a in scored and a in base:
            out[st] = {str(h): paired_test(scored[a], base[a], qset(prefix, h), seed, iters, alpha)
                       for h in (*HOPS, "all")}
    return out


def strata_tables(strata: Dict[str, List[str]], stages: List[str], scored, base, qset) -> dict:
    label = {}
    for h in HOPS:
        qs = qset("ntm", h)
        if len(strata[str(h)]) != len(qs):
            raise SystemExit(f"strata file: hop {h} has {len(strata[str(h)])} labels for {len(qs)} items")
        label.update(dict(zip(qs, strata[str(h)])))
    out: dict = {}
    for s in STRATA:
        out[s] = {}
        for h in (*HOPS, "all"):
            qs = [q for q in qset("ntm", h) if label[q] == s]
            rec: dict = {"n": len(qs)}
            for st in stages:
                a = f"ntm_{st}"
                if a not in scored or a not in base:
                    continue
                oa = sum(1 for q in qs if scored[a][q]["em"] == 1 and base[a][q]["em"] == 0)
                ob = sum(1 for q in qs if scored[a][q]["em"] == 0 and base[a][q]["em"] == 1)
                rec[st] = {"em_count_pool_ntm": int(sum(scored[a][q]["em"] for q in qs)),
                           "em_count_exp048": int(sum(base[a][q]["em"] for q in qs)),
                           "gain_count": oa - ob, "pool_only": oa, "exp048_only": ob}
            out[s][str(h)] = rec
    return out


def gap_closed(stages: List[str], scored, base, qset) -> dict:
    """Counts per stage x hop: the paraphrase gap (vanilla pool, eval250 minus NTM) and how much of it pool'
    closes on NTM. Descriptive; the eval250 baseline was decoded in another environment (ADR 0054 item 6)."""
    out = {}
    for st in stages:
        n, v = f"ntm_{st}", f"van_{st}"
        if n not in scored or n not in base or v not in base:
            continue
        rec = {}
        for h in (*HOPS, "all"):
            ev = int(sum(base[v][q]["em"] for q in qset("van", h)))
            nb = int(sum(base[n][q]["em"] for q in qset("ntm", h)))
            npool = int(sum(scored[n][q]["em"] for q in qset("ntm", h)))
            gap, closed = ev - nb, npool - nb
            rec[str(h)] = {"em_eval250_vanilla_pool": ev, "em_ntm_vanilla_pool": nb, "em_ntm_pool_prime": npool,
                           "gap_count": gap, "closed_count": closed, "closed_share": (closed / gap) if gap else None}
        out[st] = rec
    return out


def reproducibility_control(preview: dict, scored, base, qset) -> dict:
    """Raw-stage agreement with the baseline on the prompt-identical items of each set (descriptive)."""
    out = {}
    for s in SETS:
        a = f"{s}_raw"
        if a not in scored or a not in base or s not in preview.get("sets", {}):
            continue
        rec = {}
        for h in HOPS:
            idx = preview["sets"][s][str(h)].get("prompt_identical_items_0based")
            if idx is None:
                continue
            qs = [qset(s, h)[i] for i in idx]
            rec[str(h)] = {"n_prompt_identical": len(qs),
                           "pool_only": sum(1 for q in qs if scored[a][q]["em"] == 1 and base[a][q]["em"] == 0),
                           "baseline_only": sum(1 for q in qs if scored[a][q]["em"] == 0 and base[a][q]["em"] == 1)}
        out[s] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
    ap.add_argument("--baseline", action="append", default=[], metavar="NAME=ANALYSIS_DIR")
    ap.add_argument("--retrieval-preview", type=Path, default=None)
    ap.add_argument("--config", default="exp049_report.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths["data_root_resolved"])
    seed, iters, alpha = int(require(cfg, "seed")), int(require(cfg, "bootstrap_iterations")), float(require(cfg, "alpha"))
    sub = require(cfg, "analysis_subdir")
    stages = list(require(cfg, "stages"))
    names = arm_names(stages)
    gold = {}
    for s in SETS:
        gold[s] = load_gold(paths, {**cfg, **require(cfg, f"sets.{s}")}, data_root)
        if len(gold[s]) != int(require(cfg, "expected_items")):
            raise SystemExit(f"{s} set holds {len(gold[s])} questions, expected {cfg['expected_items']}")

    def qset(s: str, hop) -> List[str]:   # questions of a set and hop, in file (= manifest) order
        return [q for q in gold[s] if hop == "all" or gold[s][q][0] == hop]

    def parse(specs: List[str], what: str) -> Dict[str, Path]:
        out = {}
        for spec in specs:
            name, d = spec.split("=", 1)
            if name not in names:
                raise SystemExit(f"unknown {what} {name!r}; names are {names}")
            out[name] = Path(d)
        return out

    dirs, base_dirs = parse(args.arm, "arm"), parse(args.baseline, "baseline")
    scored = {n: score_arm(d / sub, gold[n.split("_", 1)[0]]) for n, d in dirs.items()}
    base = {}
    for n, d in base_dirs.items():
        s = n.split("_", 1)[0]
        base[n] = score_arm(d, gold[s])
        check_baseline(n, d, cfg["baselines"][n], base[n], lambda h, s=s: qset(s, h))

    per_arm = {n: {"ce_dir": str(dirs[n]).replace("\\", "/"),
                   **{str(h): cell(scored[n], qset(n.split("_", 1)[0], h), seed, iters, alpha) for h in (*HOPS, "all")}}
               for n in names if n in scored}
    family = primary_family(stages, scored, base, qset, seed, iters, alpha)
    van = secondary_paired("van", stages, scored, base, qset, seed, iters, alpha)
    strata = json.loads((_REPO_ROOT / require(cfg, "strata_file")).read_text(encoding="utf-8"))
    strata_out = strata_tables({h: strata["hops"][h]["strata"] for h in ("1", "2", "3")}, stages, scored, base, qset)
    gap = gap_closed(stages, scored, base, qset)
    repro = (reproducibility_control(json.loads(args.retrieval_preview.read_text(encoding="utf-8")), scored, base, qset)
             if args.retrieval_preview and args.retrieval_preview.exists() else None)

    status = "COMPLETE" if family["complete"] else "PARTIAL: " + "; ".join(family["pending"])
    van_missing = [st for st in stages if st not in van]
    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "label": "exp-049 (ADR 0055): MetaQA few-shot pool in its NTM train wording (pool')",
           "evaluation_sets": {"ntm": "NTM paraphrases of eval250's 750 items (experiments/exp-048/eval_set_manifest.json)",
                               "van": "eval250 (experiments/exp-039/eval_set_manifest.json)"},
           "status": status,
           "vanilla_check_status": "COMPLETE" if not van_missing else f"stage(s) {van_missing} not available",
           "arms_available": [n for n in names if n in scored], "baselines_available": [n for n in names if n in base],
           "per_arm": per_arm, "primary_family": family,
           "secondary_vanilla_check_paired": {"uncorrected": True, "per_stage": van},
           "secondary_wording_strata": strata_out, "secondary_paraphrase_gap_closed": gap,
           "secondary_decode_reproducibility_control": repro}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = [f"Status: {status} | vanilla check: {out['vanilla_check_status']}", "",
             "| arm | hop | EM | any-hit | RHits@1 | compiled | executed |", "|---|---|---|---|---|---|---|"]
    for n, p in per_arm.items():
        for h in (*HOPS, "all"):
            c = p[str(h)]
            lines.append(f"| {n} | {h} | {fmt(c, 'em')} | {fmt(c, 'any_hit')} | {fmt(c, 'rhits1')} | "
                         f"{c['compiled']['count']} | {c['executed']['count']} |")
    lines += ["", "Primary: NTM + pool' vs exp-048 NTM (vanilla pool) | stage | hop | EM pool' | EM exp-048 | "
              "gain [paired 95% CI] | pool'-only:exp-048-only | p | Holm p | verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    for t in family["tests"]:
        if "skipped" in t:
            lines.append(f"| {t['stage']} | {t['hop']} | pending | | | | | | |")
            continue
        ci = t["gain_ci95_paired_bootstrap"]
        hp = "pending" if t["holm_p"] is None else f"{t['holm_p']:.3g}"
        lines.append(f"| {t['stage']} | {t['hop']} | {t['em_a']:.3f} | {t['em_b']:.3f} | {t['gain_count']:+d}/{t['n']} "
                     f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {t['only_a']}:{t['only_b']} | {t['mcnemar_exact_p']:.3g} | {hp} | "
                     f"{t.get('verdict', '')} |")
    lines += ["", "Secondary (descriptive, uncorrected): vanilla check, eval250 + pool' vs the stored eval250 arm | stage "
              "| hop | EM pool' | EM stored | gain [paired 95% CI] | pool'-only:stored-only | p |",
              "|---|---|---|---|---|---|---|"]
    for st, per in van.items():
        for h in (*HOPS, "all"):
            v = per[str(h)]
            ci = v["gain_ci95_paired_bootstrap"]
            lines.append(f"| {st} | {h} | {v['em_a']:.3f} | {v['em_b']:.3f} | {v['gain_count']:+d}/{v['n']} "
                         f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {v['only_a']}:{v['only_b']} | {v['mcnemar_exact_p']:.3g} |")
    lines += ["", "Secondary: paraphrase gap closed (counts) | stage | hop | eval250 (vanilla pool) | NTM (vanilla pool) | "
              "NTM (pool') | gap | closed |", "|---|---|---|---|---|---|---|"]
    for st, per in gap.items():
        for h in (*HOPS, "all"):
            g = per[str(h)]
            lines.append(f"| {st} | {h} | {g['em_eval250_vanilla_pool']} | {g['em_ntm_vanilla_pool']} | "
                         f"{g['em_ntm_pool_prime']} | {g['gap_count']:+d} | {g['closed_count']:+d} |")
    lines += ["", "Secondary: wording strata (EM counts pool' / exp-048 on NTM; gain) | stratum | hop | n | per stage |",
              "|---|---|---|---|"]
    for s in STRATA:
        for h in (*HOPS, "all"):
            r = strata_out[s][str(h)]
            lines.append(f"| {s} | {h} | {r['n']} | " + "; ".join(
                f"{st} {r[st]['em_count_pool_ntm']}/{r[st]['em_count_exp048']} ({r[st]['gain_count']:+d})"
                for st in stages if st in r) + " |")
    if repro:
        lines += ["", "Secondary: decode-reproducibility control (raw stage, prompt-identical items) | set | hop | n | "
                  "pool'-only | baseline-only |", "|---|---|---|---|---|"]
        for s, per in repro.items():
            for h, r in per.items():
                lines.append(f"| {s} | {h} | {r['n_prompt_identical']} | {r['pool_only']} | {r['baseline_only']} |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
