#!/usr/bin/env python3
"""exp-042 input check: each arm's stored repo-port overall EM / SARI / GED, recomputed from its
per-item file, against (a) the eval_metrics.json written beside it and (b) any committed
experiments/<exp>/metrics.json (on the given git refs) that holds the same triple.

    python experiments/exp-042/check_stored.py --runs-root runs \
        --config configs/break_hg_rescore_exp042.json --refs origin/main origin/exp-036-037-results

Prints one line per arm and writes experiments/exp-042/stored_check.json. Nothing here re-scores.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

TOL = 1e-12
KEYS = ("break_exact_match_rate", "sari_macro", "ged_macro")


def stored_triple(per_item: Path) -> tuple[float, float, float]:
    items = json.loads(per_item.read_text(encoding="utf-8"))["items"]
    em = sum(it["break_exact_match"] for it in items) / len(items)
    sari = sum(it["sari"] for it in items) / len(items)
    geds = [it["ged"] for it in items if it["ged"] is not None]
    return em, sari, sum(geds) / len(geds)


def close(a, b) -> bool:
    return all(isinstance(y, (int, float)) and abs(x - y) <= TOL for x, y in zip(a, b))


def walk(node, path=""):
    """Yield (json-path, triple) for every dict carrying all three report-card keys."""
    if isinstance(node, dict):
        if all(k in node for k in KEYS):
            yield path, tuple(node[k] for k in KEYS)
        terms = node.get("terms")
        if isinstance(terms, list):  # decomposition_report_card layout (exp-016)
            by = {t.get("metric"): t.get("value") for t in terms if isinstance(t, dict)}
            if all(k in by for k in KEYS):
                yield f"{path}/terms", tuple(by[k] for k in KEYS)
        for k, v in node.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")


def committed(ref: str, exp: str):
    try:
        text = subprocess.run(["git", "show", f"{ref}:experiments/{exp}/metrics.json"],
                              capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except subprocess.CalledProcessError:
        return None
    return json.loads(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--refs", nargs="+", default=["origin/main"])
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("stored_check.json"))
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = {}
    for arm, rel in cfg["arms"].items():
        per_item = args.runs_root / rel
        triple = stored_triple(per_item)
        beside = per_item.with_name("eval_metrics.json")
        beside_ok = None
        if beside.is_file():
            em = json.loads(beside.read_text(encoding="utf-8"))
            beside_ok = close(triple, tuple(em.get(k) for k in KEYS))
        # the experiment that owns the evaluation, plus the experiment the arm is named for
        owners = {rel.split("/")[0], arm.split("__")[0]}
        if rel.startswith("pool_sweep/"):
            owners = {"exp-010"}
        hits = []
        for ref in args.refs:
            for exp in sorted(owners):
                doc = committed(ref, exp)
                if doc is None:
                    continue
                hits += [f"{ref}:experiments/{exp}/metrics.json{p}"
                         for p, t in walk(doc) if close(triple, t)]
        out[arm] = {"per_item": rel, "stored_overall": dict(zip(KEYS, triple)),
                    "beside_eval_metrics_equal": beside_ok, "committed_matches": hits}
        print(f"{arm:45s} beside={beside_ok!s:5s} committed_hits={len(hits)}")
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    n_b = sum(1 for v in out.values() if v["beside_eval_metrics_equal"])
    n_nb = sum(1 for v in out.values() if v["beside_eval_metrics_equal"] is None)
    n_c = sum(1 for v in out.values() if v["committed_matches"])
    print(f"arms {len(out)}; beside-file equal {n_b} (no beside file {n_nb}); "
          f"committed match {n_c}")


if __name__ == "__main__":
    main()
