#!/usr/bin/env python3
"""exp-042: build the unified hg_fork table (every arm in the thesis) from run outputs only.

    python experiments/exp-042/summarize.py <exp-042 metrics.json> configs/break_hg_rescore_exp042.json \
        experiments/exp-035/metrics.json --out-dir experiments/exp-042

Writes unified_hg_fork.csv and unified_hg_fork.md, and prints the markdown. Every number is read
from the two metrics.json files (exp-042's run and exp-035's committed run); aliases repeat their
source arm's values and say so. Nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

STRATA = ("overall", "2", "3", "4")
SET_LABEL = {"pinned600": "ADR 0007 pinned 600", "pool_sweep750": "pool_sweep dev 750",
             "dev_full": "MuSiQue dev full 2,417"}


def fmt(x) -> str:
    return "" if x is None else f"{x:.4f}"


def rows_for(metrics: dict, arm: str, label: str, source: str, eval_set: str, note: str = ""):
    fork = metrics["rescored"]["hg_fork"][arm]
    lit = metrics["rescored"]["hg_paper_literal"][arm]
    port = metrics["stored_repo_port"][arm]
    row = {"arm": label, "source_run": source, "eval_set": SET_LABEL[eval_set],
           "n": fork["overall"]["n"], "note": note}
    for s in STRATA:
        tag = "all" if s == "overall" else f"h{s}"
        row[f"{tag}_EM"] = fork[s]["break_exact_match"]
        row[f"{tag}_SARI"] = fork[s]["sari"]
        row[f"{tag}_GED"] = fork[s]["ged"]
    row["GED_dropped"] = fork["overall"]["ged_dropped"]
    row["literal_EM"] = lit["overall"]["break_exact_match"]
    row["literal_SARI"] = lit["overall"]["sari"]
    row["literal_GED"] = lit["overall"]["ged"]
    row["port_EM"] = port["overall"]["break_exact_match"]
    row["port_SARI"] = port["overall"]["sari"]
    row["port_GED"] = port["overall"]["ged"]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("exp035_metrics", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    m = json.loads(args.metrics.read_text(encoding="utf-8"))
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    m35 = json.loads(args.exp035_metrics.read_text(encoding="utf-8"))
    if m.get("limit"):
        raise SystemExit("refusing to summarise a --limit smoke run")

    def sort_key(name: str):
        exp = name.split("__")[0]
        return (int(exp.split("-")[1]), name)

    rows = []
    for arm in sorted(cfg["arms"], key=sort_key):
        rows.append(rows_for(m, arm, arm, "exp-042", cfg["eval_sets"][arm]))
    for alias, src in (("exp-012__oracle_guided_rescored", "exp-004__oracle_guided"),
                       ("exp-012__unguided_rescored", "exp-004__unguided"),
                       ("exp-034__size2000", "exp-020")):
        assert cfg["aliases"][alias] == src
        rows.append(rows_for(m, src, alias, "exp-042", cfg["eval_sets"][src],
                             note=f"alias: identical scorer inputs to {src}"))
    for arm in m35["rescored"]["hg_fork"]:
        rows.append(rows_for(m35, arm, f"exp-030__{arm}", "exp-035", "dev_full",
                             note="by reference: exp-035 metrics.json"))
    rows.sort(key=lambda r: (int(r["arm"].split("__")[0].split("-")[1]), r["arm"]))

    cols = list(rows[0].keys())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "unified_hg_fork.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    md = ["# exp-042: hg_fork Break EM / SARI / GED for every arm (GED lower is better)", "",
          "Read from `runs/exp-042/full/metrics.json` (exp-042) and "
          "`experiments/exp-035/metrics.json` (exp-030 arms). Different eval sets are not "
          "comparable with each other.", "",
          "## Overall, hg_fork, with paper-literal and repo-port overall beside it", "",
          "| arm | eval set | n | EM | SARI | GED | GED dropped | literal EM | SARI | GED "
          "| repo-port EM | SARI | GED | note |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['arm']} | {r['eval_set']} | {r['n']} | {fmt(r['all_EM'])} | "
                  f"{fmt(r['all_SARI'])} | {fmt(r['all_GED'])} | {r['GED_dropped']} | "
                  f"{fmt(r['literal_EM'])} | {fmt(r['literal_SARI'])} | {fmt(r['literal_GED'])} | "
                  f"{fmt(r['port_EM'])} | {fmt(r['port_SARI'])} | {fmt(r['port_GED'])} | "
                  f"{r['note']} |")
    md += ["", "## hg_fork per gold hop (EM / SARI / GED)", "",
           "| arm | eval set | EM h2 | EM h3 | EM h4 | SARI h2 | SARI h3 | SARI h4 "
           "| GED h2 | GED h3 | GED h4 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['arm']} | {r['eval_set']} | "
                  + " | ".join(fmt(r[f"h{h}_{k}"]) for k in ("EM", "SARI", "GED")
                               for h in (2, 3, 4)) + " |")
    md += ["", f"exp-042 wall_seconds_total: {m['wall_seconds_total']:.1f}",
           f"environment: {json.dumps(m['environment'])}",
           f"exp-042 GED dropped (hg_fork, all arms): "
           f"{sum(v['overall']['ged_dropped'] for v in m['rescored']['hg_fork'].values())}; "
           f"(hg_paper_literal): "
           f"{sum(v['overall']['ged_dropped'] for v in m['rescored']['hg_paper_literal'].values())}"]
    text = "\n".join(md) + "\n"
    (args.out_dir / "unified_hg_fork.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
