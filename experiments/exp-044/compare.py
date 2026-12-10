"""exp-044 - two small decomposers: fine-tune vs prompting per model, context pairs, placement table.

CPU, no model. Reuses exp-029's machinery unchanged (experiments/exp-029/reanalysis.py
``run_pair`` -> the evaluator's own paired bootstrap / exact McNemar / paired t, and ``holm``),
exp-036's cell helpers and exp-041's ``family`` / ``stratum_means``. Everything it computes is
fixed in experiments/exp-044/run_config.json ``compare``, committed before any exp-044 number:

- primary, per model: the 4-bit fine-tune minus the 4-bit prompting arm, Holm within
  F1_<model>_overall (7 report-card terms) and F2_<model>_per_hop (7 x hops 2/3/4 = 21) -
  exp-036's F1/F2 shape;
- context pairs (uncorrected, in no family; the confound named): fp16 vs prompted, fp16 vs 4-bit
  of the same adapter, Qwen2.5-1.5B vs Qwen2.5-7B prompting (exp-021), SmolLM2 vs Qwen2.5-1.5B;
  a pair whose file is missing is skipped and recorded;
- descriptive placement: report-card means overall and per hop for the exp-044 arms and every
  7-14B arm whose per-item file is present (missing ones are listed).

Usage (repo root)::

    python experiments/exp-044/compare.py
    python experiments/exp-044/compare.py --runs-root C:/Users/suuser/thesis/Thesis---QAv2/runs
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN_CONFIG = HERE / "run_config.json"
N_ITEMS = 600


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load_module("exp029_reanalysis", REPO / "experiments" / "exp-029" / "reanalysis.py")
C36 = _load_module("exp036_compare", REPO / "experiments" / "exp-036" / "compare.py")
C41 = _load_module("exp041_compare", REPO / "experiments" / "exp-041" / "compare.py")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, default=REPO / "runs")
    ap.add_argument("--out", type=Path, default=HERE / "compare_metrics.json")
    args = ap.parse_args(argv)
    cfg = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
    cc = cfg["compare"]
    metrics, strata = list(cc["report_card_metrics"]), list(cc["strata"])

    def under(p: str) -> Path:
        return args.runs_root / Path(p).relative_to("runs")

    all_paths = {**cc["systems"], **cc["descriptive"]["systems"]}
    systems, inputs, missing = {}, {}, {}
    for key, rel in all_paths.items():
        if key.startswith("_"):
            continue
        path = under(rel)
        if not path.exists():
            if key in cc["required_systems"]:
                raise SystemExit(f"missing per-item file for required system {key}: {path}")
            missing[key] = str(path)
            continue
        systems[key] = C36.load_items(path)
        if len(systems[key]) != N_ITEMS:
            raise SystemExit(f"{key}: {len(systems[key])} items, expected {N_ITEMS}")
        inputs[key] = {"path": str(path), "sha256": sha256(path)}

    results, fams = {}, {}
    for name, p in cc["primary_pairs"].items():
        results[name] = R.run_pair(p["system_a"], p["system_b"], tuple(strata),
                                   a=systems[p["system_a"]], b=systems[p["system_b"]])
        results[name].update(group="primary")
        for fam, fam_strata in p["families"].items():
            fams[fam] = C41.family(results, fam, name, metrics, fam_strata)
            want = cc["family_sizes"]["overall" if fam_strata == ["overall"] else "per_hop"]
            if fams[fam]["size"] != want:
                raise SystemExit(f"{fam}: size {fams[fam]['size']} != {want}")

    skipped = {}
    for name, p in cc["context_pairs"].items():
        if name.startswith("_"):
            continue
        absent = [s for s in (p["system_a"], p["system_b"]) if s not in systems]
        if absent:
            skipped[name] = f"per-item file missing for {absent}"
            continue
        results[name] = R.run_pair(p["system_a"], p["system_b"], tuple(strata),
                                   a=systems[p["system_a"]], b=systems[p["system_b"]])
        results[name].update(group="context (uncorrected, no family)", confound=p["confound"])

    placement = {k: C41.stratum_means(v, metrics, strata) for k, v in systems.items()}

    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {
        "exp_id": "exp-044", "kind": "CPU paired comparisons of per-item files + descriptive placement",
        "git_head_at_compute": git, "run_config_sha256": sha256(RUN_CONFIG),
        "evaluator_sha256": sha256(REPO / "scripts" / "musique_decompositions_evaluator.py"),
        "settings": {"seed": R.SEED, "bootstrap_iterations": R.ITER, "alpha": R.ALPHA,
                     "difference_direction": "system_a minus system_b",
                     "holm": "within each family (per model: F1 overall = 7, F2 per hop = 21); context pairs uncorrected (ADR 0036)"},
        "inputs": inputs, "missing_optional_inputs": missing, "skipped_context_pairs": skipped,
        "families": fams, "pairs": results, "placement_means": placement,
        "wording": "ADR 0036 item 4: non-significance is 'not distinguishable', never 'equal'. Context pairs carry their confound; the placement table is descriptive.",
    }
    args.out.write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for fam, f in fams.items():
        print(f"{fam}: uncorrected significant {f['uncorrected_significant']}/{f['size']}, Holm significant {f['holm_significant']}")
    for name, why in skipped.items():
        print(f"context pair {name} skipped: {why}")
    print("placement (overall means):")
    for k, v in placement.items():
        print(f"  {k:40s} " + " ".join(f"{m}={v['overall'][m]:.3f}" for m in metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
