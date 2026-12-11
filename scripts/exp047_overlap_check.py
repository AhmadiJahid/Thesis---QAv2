#!/usr/bin/env python3
"""exp-047 (ADR 0053): overlap checks of the fresh MetaQA set, before any decode.

Asserts, and writes the counts of (no text):

1. the fresh set's drawn lines share no 0-based line index, per hop, with exp-039's eval250
   (the two committed manifests; no data needed);
2. the fresh set's questions share no question sha256 with eval250's (manifests, all hops);
3. no few-shot pool question (``few_shot/few_shot_decompositions.json``, the pool exp-039's
   qwen_prompted retrieves exemplars from) equals a fresh-set question after
   ``prompt_variants.normalize_question`` (the decoder's own overlap rule);
4. when the eval250 files are present (laptop), no normalised question text is shared between
   the fresh set and eval250 over all hops (an independent re-check of 2, on the text itself).

exp-039's decode config carries no ``prompt_variant`` block, so the decoder does not run its own
pool/eval assertion on this path; this script is that assertion, run by ``experiments/exp-047/run.sh``
before the smoke and the decode.

    python scripts/exp047_overlap_check.py --out experiments/exp-047/overlap_checks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from prompt_variants import normalize_question, pool_eval_overlap  # noqa: E402
from run_config import load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
FRESH_MANIFEST = "experiments/exp-047/eval_set_manifest.json"
EVAL250_MANIFEST = "experiments/exp-039/eval_set_manifest.json"


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_lines(p: Path) -> list[str]:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def manifest_overlap(fresh: dict, ev: dict) -> dict:
    """Line-index overlap per hop and question-sha256 overlap over all hops, from the manifests."""
    per_hop = {str(h): len(set(fresh["hops"][str(h)]["line_indices_0based"])
                           & set(ev["hops"][str(h)]["line_indices_0based"])) for h in HOPS}
    fq = {s for h in HOPS for s in fresh["hops"][str(h)]["question_sha256"]}
    eq = {s for h in HOPS for s in ev["hops"][str(h)]["question_sha256"]}
    return {"line_overlap_per_hop": per_hop, "question_sha256_overlap": len(fq & eq),
            "fresh_questions": len(fq), "eval250_questions": len(eq)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    fresh_m = json.loads((_REPO_ROOT / FRESH_MANIFEST).read_text(encoding="utf-8"))
    ev_m = json.loads((_REPO_ROOT / EVAL250_MANIFEST).read_text(encoding="utf-8"))
    out: dict = {"fresh_manifest": FRESH_MANIFEST, "fresh_manifest_sha256_lf": sha256_lf(_REPO_ROOT / FRESH_MANIFEST),
                 "eval250_manifest": EVAL250_MANIFEST, "eval250_manifest_sha256_lf": sha256_lf(_REPO_ROOT / EVAL250_MANIFEST),
                 "fresh_seed": fresh_m["seed"], "manifests": manifest_overlap(fresh_m, ev_m)}

    fresh_qs, files = [], {}
    for h in HOPS:
        f = resolve_path(require(paths, "datasets.metaqa_fresh250_questions_template").format(hop=h), data_root)
        qs = read_lines(f)
        got = [hashlib.sha256(q.encode("utf-8")).hexdigest() for q in qs]
        if got != fresh_m["hops"][str(h)]["question_sha256"]:
            raise SystemExit(f"{f}: questions do not match {FRESH_MANIFEST} (rebuild with run.sh eval_set)")
        files[f"fresh_{h}hop_sha256"] = sha256_lf(f)
        fresh_qs += qs
    out["fresh_files"] = files

    pool_path = resolve_path(require(paths, "repo.few_shot_decompositions"), _REPO_ROOT)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    pool_qs = [it["question"] for key in ("1hop", "2hop", "3hop") for it in pool.get(key, [])]
    out["few_shot_pool"] = {"path": str(pool_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
                            "sha256_lf": sha256_lf(pool_path), "pool_questions": len(pool_qs),
                            "overlap_with_fresh": len(pool_eval_overlap(pool_qs, fresh_qs))}

    ev_files = [resolve_path(require(paths, "datasets.metaqa_eval250_questions_template").format(hop=h), data_root)
                for h in HOPS]
    if all(f.exists() for f in ev_files):
        ev_norm = {normalize_question(q) for f in ev_files for q in read_lines(f)}
        out["text_overlap_fresh_vs_eval250"] = sum(normalize_question(q) in ev_norm for q in fresh_qs)
    else:
        out["text_overlap_fresh_vs_eval250"] = None
        out["text_overlap_note"] = "eval250 files not present here; checks 1-2 (manifests) still ran"

    print(json.dumps(out, indent=1))
    m = out["manifests"]
    bad = (any(m["line_overlap_per_hop"].values()) or m["question_sha256_overlap"]
           or out["few_shot_pool"]["overlap_with_fresh"] or out["text_overlap_fresh_vs_eval250"]
           or len(fresh_qs) != 750 or len(set(fresh_qs)) != 750)
    if bad:
        raise SystemExit("REFUSING: the fresh set overlaps eval250 or the few-shot pool (or is not 750 distinct questions)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
