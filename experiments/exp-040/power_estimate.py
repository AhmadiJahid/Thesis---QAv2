#!/usr/bin/env python3
"""exp-040: rough minimum detectable differences for the 50-per-hop design (CPU; an ESTIMATE).

Not an exp-040 result. It reads stored per-item files of OTHER experiments to estimate how
often two v2 Mistral arms that differ only in their retrieved exemplars disagree per item,
then asks what effect the exp-040 tests could detect with 80% power at n = 150 overall and
n = 50 per hop (and, for reference, at the dropped design's 600 / 200).

Analog pairs: stored exp-020 (read through exp-032's re-parse) against each exp-034 pool-size
arm size3000..size10000 (exp-031 re-parsed; same model, prompt, decoding and eval set as
exp-020; only the pool, hence the retrieved exemplars, differs). That masking moves the
exemplars about as much as a pool-size change does is an ASSUMPTION.

- Binary terms (exact McNemar): the per-item discordance rate d = P(a != b) is taken as the
  median over the 8 analog pairs, per stratum. For a true difference delta = p10 - p01, the
  power of a two-sided exact McNemar test at level alpha is computed exactly (binomial over
  the number of discordant pairs, then over the split). The MDD is the smallest delta on a
  0.5-point grid with power >= 0.8.
- Continuous terms (paired t): MDD = (t_{1-alpha/2} + t_{0.8}) * sd_diff / sqrt(n), with
  sd_diff the median over the analog pairs of the per-item difference's standard deviation.

alpha: 0.05 uncorrected, and Holm's first step in each family (0.05/14 overall, 0.05/42 per
hop) - the bar the single smallest p must clear for anything in the family to survive.

    python experiments/exp-040/power_estimate.py --runs-root <path to runs> \
        --out experiments/exp-040/power_estimate.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

BINARY = ("break_exact_match", "hop_count_exact_match", "under_decomposition", "over_decomposition")
CONTINUOUS = ("sari", "ged", "chain_validity")
SIZES = (3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000)
STRATA = ("overall", "2", "3", "4")


def load(p: Path) -> dict[str, dict]:
    return {str(r["item_id"]): r for r in json.loads(p.read_text(encoding="utf-8"))["items"]}


def mcnemar_power(n: int, d: float, delta: float, alpha: float) -> float:
    if delta <= 0 or delta > d:
        return 0.0
    q = (d + delta) / (2 * d)                      # P(discordant pair favours a)
    power = 0.0
    for D in range(1, n + 1):
        pD = stats.binom.pmf(D, n, d)
        if pD < 1e-12:
            continue
        k = np.arange(D + 1)
        pv = np.minimum(1.0, 2 * stats.binom.cdf(np.minimum(k, D - k), D, 0.5))
        power += pD * float(stats.binom.pmf(k, D, q)[pv < alpha].sum())
    return power


def mdd_binary(n: int, d: float, alpha: float, target: float = 0.8) -> float | None:
    delta = 0.005
    while delta <= d + 1e-9:
        if mcnemar_power(n, d, delta, alpha) >= target:
            return round(delta, 3)
        delta += 0.005
    return None                                    # not reachable at this discordance


def mdd_t(n: int, sd: float, alpha: float, target: float = 0.8) -> float:
    df = n - 1
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(target, df)) * sd / math.sqrt(n)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    base = load(args.runs_root / "exp-032" / "exp-020" / "eval" / "eval_per_item.json")
    disc = {s: {m: [] for m in BINARY} for s in STRATA}
    sds = {s: {m: [] for m in CONTINUOUS} for s in STRATA}
    for size in SIZES:
        other = load(args.runs_root / "exp-034" / f"size{size}" / "eval" / "eval_per_item.json")
        assert set(other) == set(base), size
        for s in STRATA:
            ids = [i for i in base if s == "overall" or str(base[i]["gold_hop_count"]) == s]
            for m in BINARY:
                disc[s][m].append(sum(float(base[i][m]) != float(other[i][m]) for i in ids) / len(ids))
            for m in CONTINUOUS:
                diffs = [float(base[i][m]) - float(other[i][m]) for i in ids
                         if base[i][m] is not None and other[i][m] is not None]
                sds[s][m].append(statistics.stdev(diffs))
    alphas = {"uncorrected_0.05": 0.05, "holm_first_step_F1_0.05/14": 0.05 / 14,
              "holm_first_step_F2_0.05/42": 0.05 / 42}
    designs = {"exp040_150": {"overall": 150, "2": 50, "3": 50, "4": 50},
               "dropped_600": {"overall": 600, "2": 200, "3": 200, "4": 200}}
    out: dict = {
        "_note": "ESTIMATE for planning, not an exp-040 result. Analog: stored exp-020 (exp-032 re-parse) vs exp-034 "
                 "size3000..size10000; assumes masking moves exemplars about as much as a pool-size change. MDD = "
                 "smallest true difference (proportion points for binary terms; metric units for continuous) detectable "
                 "with 80% power, two-sided. null = not reachable: even a difference as large as the discordance rate "
                 "itself (every discordant pair favouring one arm) has < 80% power, because too few discordant pairs "
                 "are expected at that n.",
        "analog_pairs": [f"exp-032/exp-020 vs exp-034/size{s}" for s in SIZES],
        "discordance_rate_median": {s: {m: round(statistics.median(v), 4) for m, v in disc[s].items()} for s in STRATA},
        "discordance_rate_range": {s: {m: [round(min(v), 4), round(max(v), 4)] for m, v in disc[s].items()} for s in STRATA},
        "sd_paired_diff_median": {s: {m: round(statistics.median(v), 4) for m, v in sds[s].items()} for s in STRATA},
        "mdd": {},
    }
    for dname, ns in designs.items():
        out["mdd"][dname] = {}
        for s in STRATA:
            relevant = {"uncorrected_0.05", "holm_first_step_F1_0.05/14"} if s == "overall" else \
                {"uncorrected_0.05", "holm_first_step_F2_0.05/42"}
            cell = {}
            for an, a in alphas.items():
                if an not in relevant:
                    continue
                cell[an] = {
                    **{m: mdd_binary(ns[s], statistics.median(disc[s][m]), a) for m in BINARY},
                    **{m: round(mdd_t(ns[s], statistics.median(sds[s][m]), a), 4) for m in CONTINUOUS},
                }
            out["mdd"][dname][f"{s} (n={ns[s]})"] = cell
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["mdd"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
