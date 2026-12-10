#!/usr/bin/env python3
"""exp-044 gates (CPU, stdlib only), thresholds from experiments/exp-044/run_config.json.

    python experiments/exp-044/gates.py train  --run-dir <train run dir> --model <folder> --commit <sha> --out <json>
    python experiments/exp-044/gates.py decode --run-dir <decomposer run dir> --model <folder> \
        --task musique|metaqa --kind canary|full --role adapter|prompted --precision 4bit|none \
        --commit <sha> --out <json>

``train``: exp-026's training run with only the base model changed - the pinned pool (sha256),
all 2,000 rows with exp-026's hop mix, 0 overlap with the pinned 600, 4-bit, seed 42, 250
optimizer steps, this model's model_id, the launch commit on a clean tree, ceiling asserted.

``decode``: structural checks (row counts - 600 = 200/hop on MuSiQue, 750 = 250/hop on MetaQA,
20 on a canary -, the launch commit, ceiling asserted, the requested precision, the retrieval
artifact's sha256 and the 45 anchor prompts on a full MuSiQue run, --no-few-shot and adapter
prompt parity for adapter runs, few-shot on for prompted runs), then output health
(run_config.json ``output_health``): only a numerically broken run blocks - too many empty rows
or rows with a run of '!' - and rows at max_new_tokens are reported, never blocking. Writes the
checks to --out either way and exits 3 if any fails.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "run_config.json"


def train_checks(m: dict, gate: dict, *, model_id: str, commit: str) -> dict:
    return {
        "training_source_sha256": m["training_source_sha256"] == gate["training_source_sha256"],
        "num_examples": m["dataset"]["num_examples"] == gate["num_examples"],
        "hop_counts": {str(k): v for k, v in m["dataset"]["hop_counts"].items()} == gate["hop_counts"],
        "eval_overlap": m["eval_overlap"]["overlap_count"] == gate["eval_overlap_count"],
        "quantization": m["quantization"] == gate["quantization"],
        "model_id": m["model_id"] == model_id,
        "global_step": m["train_result"]["global_step"] == gate["global_step"],
        "seed": int(m["seed"]) == int(gate["seed"]),
        "ceiling_asserted": bool(m["base_model_size"]["ceiling_asserted"]) and bool(m["lora_model_size"]["ceiling_asserted"]),
        "commit": m["git"]["commit"] == commit,
        "clean_tree": m["git"]["dirty"] is False,
        "not_dry_run": m.get("dry_run") is False,
    }


def health(rows: list[dict], oh: dict, expected: int, kind: str) -> dict:
    empty = sum(1 for r in rows if not str(r.get("decomposition") or "").strip())
    marker = oh["degenerate_marker"]
    degenerate = sum(1 for r in rows if marker in str(r.get("decomposition_raw") or r.get("decomposition") or ""))
    at_cap = sum(1 for r in rows if r.get("hit_max_new_tokens"))
    frac = oh["max_empty_fraction_full"] if kind == "full" else oh["max_empty_fraction_canary"]
    return {"rows": len(rows), "empty": empty, "degenerate": degenerate, "at_max_new_tokens_reported_only": at_cap,
            "max_empty": math.floor(float(frac) * expected),
            "max_degenerate": math.floor(float(oh["max_degenerate_fraction"]) * expected)}


def decode_checks(dm: dict, dc: dict, rows: list[dict], cfg: dict, *, task: str, kind: str, role: str,
                  precision: str, model_id: str, commit: str) -> tuple[dict, dict]:
    gate = cfg["eval_gate"] if task == "musique" else cfg["metaqa_gate"]
    expected = gate["rows"] if kind == "full" else int(cfg["canary"]["rows"])
    h = health(rows, cfg["output_health"], expected, kind)
    checks = {
        "rows": len(rows) == expected and dm["rows_loaded_total"] == expected,
        "commit": dc["git"]["commit"] == commit,
        "clean_tree": dc["git"].get("dirty") is False,
        "model_id": dc.get("model_id") == model_id,
        "ceiling_asserted": bool(dm["model_size"]["ceiling_asserted"]),
        "precision": dc["quantization"] == precision,
        "not_dry_run": dm.get("dry_run") is False,
        "empty_within_threshold": h["empty"] <= h["max_empty"],
        "not_all_empty": h["empty"] < h["rows"] if h["rows"] else False,
        "degenerate_within_threshold": h["degenerate"] <= h["max_degenerate"],
    }
    if task == "musique":
        checks["retrieval_sha256"] = dc["retrieval"]["input_sha256"] == gate["retrieval_input_sha256"]
    if kind == "full":
        checks["rows_per_hop"] = {str(k): v for k, v in dm["rows_loaded_per_hop"].items()} == gate["rows_per_hop"]
        if task == "musique":
            checks["anchors"] = dm["anchor_prompts_logged"] == gate["anchor_prompts_expected"]
    if role == "adapter":
        checks["no_few_shot"] = dm["no_few_shot"] is True
        par = dm["adapter_prompt_parity"]
        checks["adapter_prompt_parity"] = bool(par["checked"]) and len(par["mismatches"]) == 0
    else:
        checks["few_shot"] = dm["no_few_shot"] is False
    return checks, h


def main(argv: list[str] | None = None) -> int:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("train", "decode"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=sorted(cfg["models"]))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", choices=("musique", "metaqa"))
    ap.add_argument("--kind", choices=("canary", "full"))
    ap.add_argument("--role", choices=("adapter", "prompted"))
    ap.add_argument("--precision", choices=("4bit", "none"))
    a = ap.parse_args(argv)
    model_id = cfg["models"][a.model]["model_id"]
    load = lambda name: json.loads((a.run_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    if a.what == "train":
        checks, extra = train_checks(load("metrics.json"), cfg["train"]["gate"], model_id=model_id, commit=a.commit), {}
    else:
        if not (a.task and a.kind and a.role and a.precision):
            ap.error("decode needs --task, --kind, --role and --precision")
        checks, extra = decode_checks(load("metrics.json"), load("config.json"), load("results.json"), cfg,
                                      task=a.task, kind=a.kind, role=a.role, precision=a.precision,
                                      model_id=model_id, commit=a.commit)
    rep = {"what": a.what, "model": a.model, "run_dir": str(a.run_dir), "checks": checks, "health": extra,
           "ok": all(checks.values())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[exp-044] {a.what} gate {a.model} {'OK' if rep['ok'] else 'FAILED'}: {json.dumps(checks)} {extra}")
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
