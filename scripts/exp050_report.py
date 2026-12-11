#!/usr/bin/env python3
"""exp-050 (ADR 0056): does R2 (exp-046's relation classifier retrained on vanilla + NTM train 1-hop questions)
change strict EM over exp-046's R?

Arms (strict compile-execute run dirs of the unchanged ``scripts/run_metaqa_compile_execute.py``): ``<s>_r2`` = R2
applied to set s's stored repaired predictions (s = ntm: exp-048's NTM 750; van: eval250, exp-043 A; fresh:
exp-047's fresh 750). Baselines (``--baseline``): ``<s>_repaired`` and ``<s>_r``, the stored per-item dumps of the
same predictions without a fallback and with exp-046's frozen R, each refused unless it hashes to its pin and
reproduces its committed per-hop EM counts.

- Per arm x hop (1, 2, 3, all): EM, any-hit, RHits@1, compiled, executed with seeded bootstrap CIs.
- **Primary** (ADR 0056 item 4): per hop, exact two-sided McNemar on EM, ntm_r2 vs ntm_r, paired item by item;
  Holm over the 3 tests. Verdict: "R2 higher" / "R2 lower" when Holm p < alpha, else "no significant difference".
- **Secondary, descriptive, uncorrected**: (a) van_r2 vs van_r and fresh_r2 vs fresh_r per hop (same paired
  test) with the non-inferiority-style reading (paired-bootstrap CI lower bound >= -margin); (b) NTM pooled over
  hops; (c) the paraphrase gap closed: gap = EM(van_r) - EM(ntm_r), closed = EM(ntm_r2) - EM(ntm_r); (d) exp-048's
  wording strata on NTM; (e) each set's R2 and R gains over the repaired input, and R2's em lost vs input (must be 0).

    python scripts/exp050_report.py --arm ntm_r2=runs/exp-050/arms/ntm_r2 ... \
        --baseline ntm_r=runs/exp-050/baseline/ntm_r/analysis ... --out experiments/exp-050/metrics.json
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

SETS = ("ntm", "van", "fresh")
STRATA = ("unchanged", "changed_train_wording", "changed_new_wording")
DUMPS = ("success.json", "compile_fail.json", "exec_fail.json")
ARMS = tuple(f"{s}_r2" for s in SETS)
BASELINES = tuple(f"{s}_{b}" for s in SETS for b in ("repaired", "r"))


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def set_of(name: str) -> str:
    return name.split("_", 1)[0]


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
    return "R2 higher" if t["gain_count"] > 0 else "R2 lower"


def primary_family(scored: Dict[str, dict], base: Dict[str, dict], qset, seed: int, iters: int, alpha: float) -> dict:
    tests, pending = [], []
    for h in HOPS:
        row = {"hop": h, "a": "ntm_r2 (R2)", "b": "ntm_r (exp-046 R, exp-048 exp046_r)"}
        if "ntm_r2" not in scored or "ntm_r" not in base:
            row["skipped"] = "arm or baseline not available"
            pending.append(f"hop {h}")
        else:
            row.update(paired_test(scored["ntm_r2"], base["ntm_r"], qset("ntm", h), seed, iters, alpha))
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


def noninferiority_reading(t: dict, margin: float) -> str:
    lo = t["gain_ci95_paired_bootstrap"][0]
    return ("not worse than R beyond the margin" if lo >= -margin
            else "cannot exclude a loss of more than the margin")


def secondary_paired(s: str, scored, base, qset, seed, iters, alpha, margin) -> dict:
    a, b = f"{s}_r2", f"{s}_r"
    if a not in scored or b not in base:
        return {}
    out = {}
    for h in (*HOPS, "all"):
        t = paired_test(scored[a], base[b], qset(s, h), seed, iters, alpha)
        t["noninferiority_reading"] = noninferiority_reading(t, margin)
        out[str(h)] = t
    return out


def gains_over_input(s: str, scored, base, qset) -> dict:
    """R2's and R's paired gains over the repaired input; a fallback can only add EM (ADR 0052 item 2)."""
    a, rep, r = f"{s}_r2", f"{s}_repaired", f"{s}_r"
    if a not in scored or rep not in base or r not in base:
        return {}
    out = {}
    for h in (*HOPS, "all"):
        qs = qset(s, h)
        rec = {"n": len(qs), "em_count_repaired": int(sum(base[rep][q]["em"] for q in qs))}
        for name, rows in (("r2", scored[a]), ("r", base[r])):
            rec[f"em_count_{name}"] = int(sum(rows[q]["em"] for q in qs))
            rec[f"gained_vs_input_{name}"] = sum(1 for q in qs if rows[q]["em"] == 1 and base[rep][q]["em"] == 0)
            rec[f"em_lost_vs_input_{name}"] = sum(1 for q in qs if rows[q]["em"] == 0 and base[rep][q]["em"] == 1)
        out[str(h)] = rec
    return out


def gap_closed(scored, base, qset) -> dict:
    """Counts per hop: the paraphrase gap at the R stage (eval250 minus NTM, the same items) and how much R2 closes
    on NTM. Descriptive: the gap also carries the decode difference (ADR 0054 item 6)."""
    if "ntm_r2" not in scored or "ntm_r" not in base or "van_r" not in base:
        return {}
    out = {}
    for h in (*HOPS, "all"):
        ev = int(sum(base["van_r"][q]["em"] for q in qset("van", h)))
        nr = int(sum(base["ntm_r"][q]["em"] for q in qset("ntm", h)))
        n2 = int(sum(scored["ntm_r2"][q]["em"] for q in qset("ntm", h)))
        gap, closed = ev - nr, n2 - nr
        rec = {"em_eval250_r": ev, "em_ntm_r": nr, "em_ntm_r2": n2, "gap_count": gap, "closed_count": closed,
               "closed_share": (closed / gap) if gap else None}
        if "van_r2" in scored:
            v2 = int(sum(scored["van_r2"][q]["em"] for q in qset("van", h)))
            rec["em_eval250_r2"], rec["gap_count_r2"] = v2, v2 - n2
        out[str(h)] = rec
    return out


def strata_tables(strata: Dict[str, List[str]], scored, base, qset) -> dict:
    if "ntm_r2" not in scored or "ntm_r" not in base:
        return {}
    label = {}
    for h in HOPS:
        qs = qset("ntm", h)
        if len(strata[str(h)]) != len(qs):
            raise SystemExit(f"strata file: hop {h} has {len(strata[str(h)])} labels for {len(qs)} items")
        label.update(dict(zip(qs, strata[str(h)])))
    a, b = scored["ntm_r2"], base["ntm_r"]
    out: dict = {}
    for s in STRATA:
        out[s] = {}
        for h in (*HOPS, "all"):
            qs = [q for q in qset("ntm", h) if label[q] == s]
            oa = sum(1 for q in qs if a[q]["em"] == 1 and b[q]["em"] == 0)
            ob = sum(1 for q in qs if a[q]["em"] == 0 and b[q]["em"] == 1)
            out[s][str(h)] = {"n": len(qs), "em_count_r2": int(sum(a[q]["em"] for q in qs)),
                              "em_count_r": int(sum(b[q]["em"] for q in qs)), "gain_count": oa - ob,
                              "r2_only": oa, "r_only": ob}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=CE_DIR")
    ap.add_argument("--baseline", action="append", default=[], metavar="NAME=ANALYSIS_DIR")
    ap.add_argument("--config", default="exp050_report.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths["data_root_resolved"])
    seed, iters, alpha = int(require(cfg, "seed")), int(require(cfg, "bootstrap_iterations")), float(require(cfg, "alpha"))
    margin = float(require(cfg, "noninferiority_margin"))
    sub = require(cfg, "analysis_subdir")

    def parse(specs: List[str], allowed, what: str) -> Dict[str, Path]:
        out = {}
        for spec in specs:
            name, d = spec.split("=", 1)
            if name not in allowed:
                raise SystemExit(f"unknown {what} {name!r}; names are {list(allowed)}")
            out[name] = Path(d)
        return out

    dirs, base_dirs = parse(args.arm, ARMS, "arm"), parse(args.baseline, BASELINES, "baseline")
    needed = sorted({set_of(n) for n in (*dirs, *base_dirs)}, key=SETS.index)
    gold = {}
    for s in needed:
        gold[s] = load_gold(paths, {**cfg, **require(cfg, f"sets.{s}")}, data_root)
        if len(gold[s]) != int(require(cfg, "expected_items")):
            raise SystemExit(f"{s} set holds {len(gold[s])} questions, expected {cfg['expected_items']}")

    def qset(s: str, hop) -> List[str]:   # questions of a set and hop, in file (= manifest) order
        return [q for q in gold[s] if hop == "all" or gold[s][q][0] == hop]

    scored = {n: score_arm(d / sub, gold[set_of(n)]) for n, d in dirs.items()}
    base = {}
    for n, d in base_dirs.items():
        s = set_of(n)
        base[n] = score_arm(d, gold[s])
        check_baseline(n, d, cfg["baselines"][n], base[n], lambda h, s=s: qset(s, h))

    per_arm = {n: {"source": str(dirs[n]).replace("\\", "/") if n in dirs else str(base_dirs[n]).replace("\\", "/"),
                   **{str(h): cell((scored.get(n) or base[n]), qset(set_of(n), h), seed, iters, alpha)
                      for h in (*HOPS, "all")}}
               for s in SETS for n in (f"{s}_repaired", f"{s}_r", f"{s}_r2") if n in scored or n in base}
    family = primary_family(scored, base, qset, seed, iters, alpha)
    sec = {s: secondary_paired(s, scored, base, qset, seed, iters, alpha, margin) for s in ("van", "fresh")}
    ntm_pooled = (paired_test(scored["ntm_r2"], base["ntm_r"], qset("ntm", "all"), seed, iters, alpha)
                  if "ntm_r2" in scored and "ntm_r" in base else None)
    gains = {s: gains_over_input(s, scored, base, qset) for s in SETS}
    lost = {s: g["all"]["em_lost_vs_input_r2"] for s, g in gains.items() if g}
    strata = json.loads((_REPO_ROOT / require(cfg, "strata_file")).read_text(encoding="utf-8"))
    strata_out = strata_tables({h: strata["hops"][h]["strata"] for h in ("1", "2", "3")}, scored, base, qset)
    gap = gap_closed(scored, base, qset)

    status = "COMPLETE" if family["complete"] else "PARTIAL: " + "; ".join(family["pending"])
    out = {"script": Path(__file__).name, "created_utc": now_iso(), "seed": seed, "bootstrap_iterations": iters,
           "alpha": alpha, "noninferiority_margin": margin,
           "label": "exp-050 (ADR 0056): R2 = exp-046's relation classifier retrained on vanilla + NTM train 1-hop",
           "evaluation_sets": {"ntm": "NTM paraphrases of eval250's 750 items (experiments/exp-048/eval_set_manifest.json)",
                               "van": "eval250 (experiments/exp-039/eval_set_manifest.json)",
                               "fresh": "exp-047's fresh 250/hop sample (experiments/exp-047)"},
           "status": status, "arms_available": sorted(scored), "baselines_available": sorted(base),
           "per_arm": per_arm, "primary_family": family,
           "secondary_vanilla_eval250_paired": {"uncorrected": True, "per_hop": sec["van"]},
           "secondary_fresh_paired": {"uncorrected": True, "per_hop": sec["fresh"]},
           "secondary_ntm_pooled_paired": ntm_pooled,
           "secondary_gains_over_repaired_input": gains, "em_lost_vs_input_r2": lost,
           "secondary_paraphrase_gap_closed": gap, "secondary_wording_strata": strata_out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    def fmt(c: dict, m: str) -> str:
        return f"{c[m]['mean']:.3f} [{c[m]['ci95'][0]:.3f}, {c[m]['ci95'][1]:.3f}]"
    lines = [f"Status: {status} | em lost vs repaired input (R2): {lost}", "",
             "| arm | hop | EM | any-hit | RHits@1 | compiled | executed |", "|---|---|---|---|---|---|---|"]
    for n, p in per_arm.items():
        for h in (*HOPS, "all"):
            c = p[str(h)]
            lines.append(f"| {n} | {h} | {fmt(c, 'em')} | {fmt(c, 'any_hit')} | {fmt(c, 'rhits1')} | "
                         f"{c['compiled']['count']} | {c['executed']['count']} |")
    lines += ["", "Primary: R2 vs R on NTM | hop | EM R2 | EM R | gain [paired 95% CI] | R2-only:R-only | p | Holm p | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for t in family["tests"]:
        if "skipped" in t:
            lines.append(f"| {t['hop']} | pending | | | | | | |")
            continue
        ci = t["gain_ci95_paired_bootstrap"]
        hp = "pending" if t["holm_p"] is None else f"{t['holm_p']:.3g}"
        lines.append(f"| {t['hop']} | {t['em_a']:.3f} | {t['em_b']:.3f} | {t['gain_count']:+d}/{t['n']} "
                     f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {t['only_a']}:{t['only_b']} | {t['mcnemar_exact_p']:.3g} | {hp} | "
                     f"{t.get('verdict', '')} |")
    if ntm_pooled:
        ci = ntm_pooled["gain_ci95_paired_bootstrap"]
        lines.append(f"| all (secondary) | {ntm_pooled['em_a']:.3f} | {ntm_pooled['em_b']:.3f} | "
                     f"{ntm_pooled['gain_count']:+d}/{ntm_pooled['n']} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                     f"{ntm_pooled['only_a']}:{ntm_pooled['only_b']} | {ntm_pooled['mcnemar_exact_p']:.3g} | | |")
    for s, title in (("van", "vanilla eval250"), ("fresh", "fresh sample")):
        lines += ["", f"Secondary (descriptive, uncorrected): {title}, R2 vs R | hop | EM R2 | EM R | gain [paired 95% CI] | "
                  f"R2-only:R-only | p | reading (margin {margin}) |", "|---|---|---|---|---|---|---|"]
        for h, v in sec[s].items():
            ci = v["gain_ci95_paired_bootstrap"]
            lines.append(f"| {h} | {v['em_a']:.3f} | {v['em_b']:.3f} | {v['gain_count']:+d}/{v['n']} "
                         f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {v['only_a']}:{v['only_b']} | {v['mcnemar_exact_p']:.3g} | "
                         f"{v['noninferiority_reading']} |")
    lines += ["", "Secondary: gains over the repaired input (counts) | set | hop | repaired | R | R2 | R2 lost vs input |",
              "|---|---|---|---|---|---|"]
    for s, per in gains.items():
        for h, g in per.items():
            lines.append(f"| {s} | {h} | {g['em_count_repaired']} | {g['em_count_r']} | {g['em_count_r2']} | "
                         f"{g['em_lost_vs_input_r2']} |")
    lines += ["", "Secondary: paraphrase gap closed (counts) | hop | eval250 R | NTM R | NTM R2 | gap | closed |",
              "|---|---|---|---|---|---|"]
    for h, g in gap.items():
        lines.append(f"| {h} | {g['em_eval250_r']} | {g['em_ntm_r']} | {g['em_ntm_r2']} | {g['gap_count']:+d} | "
                     f"{g['closed_count']:+d} |")
    lines += ["", "Secondary: wording strata on NTM (EM counts R2 / R; gain) | stratum | hop | n | R2 / R (gain) |",
              "|---|---|---|---|"]
    for s in STRATA:
        for h in (*HOPS, "all"):
            if s in strata_out:
                r = strata_out[s][str(h)]
                lines.append(f"| {s} | {h} | {r['n']} | {r['em_count_r2']} / {r['em_count_r']} ({r['gain_count']:+d}) |")
    table = "\n".join(lines)
    args.out.with_suffix(".tables.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
