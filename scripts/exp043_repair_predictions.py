#!/usr/bin/env python3
"""exp-043 (ADR 0049): write the repaired copy of one exp-039 arm's stored decompositions.

Only items that produced NO answer set in the strict exp-039 compile-execute (a compile failure
or an execution failure, read from that run's ``analysis/success.json``) pass through
``metaqa_compile_repair.repair_decomposition``; every item that executed keeps its decomposition
byte-identical. The output is a predictions file in the decomposer's ``results.json`` shape, so
the UNCHANGED ``scripts/run_metaqa_compile_execute.py`` (strict config) scores it.

Each row gains ``exp043_repair_classes`` (the classes of the rules that changed its text, empty
if none) and ``exp043_decomposition_exp039`` (the stored text). No gold is read here.

    python scripts/exp043_repair_predictions.py --predictions <arm>/results.json \
        --before-ce runs/exp-043/before/<arm>/ce --out runs/exp-043/after/<arm>/predictions/results.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kg import build_metaqa_kg  # noqa: E402
from metaqa_compile_repair import kb_movies, repair_decomposition  # noqa: E402
from run_config import load_paths, require, resolve_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--before-ce", type=Path, required=True,
                    help="The strict exp-039 compile-execute run of the same predictions (holds analysis/).")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = load_paths("paths.json")
    kg = build_metaqa_kg(resolve_path(require(paths, "datasets.metaqa_kb"), Path(paths["data_root_resolved"])))
    movies = kb_movies(kg)

    rows = json.loads(args.predictions.read_text(encoding="utf-8"))
    executed = {it["question"] for it in json.loads(
        (args.before_ce / "analysis" / "success.json").read_text(encoding="utf-8"))}

    out, classes, touched, changed = [], Counter(), 0, 0
    for row in rows:
        row = dict(row)
        dec = row.get("decomposition")
        fired: list = []
        reversed_refs: list = []
        if row["question"] not in executed and isinstance(dec, str) and dec.strip():
            touched += 1
            new, fired = repair_decomposition(dec, movies, reversed_refs)
            if new != dec:
                changed += 1
                row["decomposition"] = new
        row["exp043_repair_classes"] = fired
        # steps where "[#k] >> P" took the reverse wording ([#k] held values): the sensitivity
        # analysis counts these items as failures (ADR 0049)
        row["exp043_arrow_ref_reversed_steps"] = reversed_refs
        row["exp043_decomposition_exp039"] = dec
        classes.update(fired)
        out.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = args.predictions.parent / "config.json"
    if cfg.exists():  # keep the decomposer trace run_metaqa_compile_execute.py reads
        shutil.copyfile(cfg, args.out.parent / "config.json")
    summary = {"rows": len(rows), "not_executed_before": touched, "text_changed": changed,
               "class_counts": dict(classes)}
    (args.out.parent / "repair_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
