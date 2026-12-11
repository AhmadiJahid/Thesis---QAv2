#!/usr/bin/env python3
"""exp-048 (ADR 0054): checks of the NTM paraphrase set before any decode.

Asserts, and writes the counts of (no text):

1. the NTM set's items are exp-039's eval250 items, in the same order: the committed exp-048
   manifest's 0-based line indices equal exp-039's per hop, and its ``vanilla_question_sha256``
   equal exp-039's ``question_sha256`` (so item i of every NTM arm pairs with item i of every
   eval250 arm);
2. the NTM question files on disk hash, line by line, to the manifest's ``question_sha256``;
3. the 750 NTM questions are distinct after ``prompt_variants.normalize_question``;
4. no few-shot pool question (``few_shot/few_shot_decompositions.json``, the pool exp-039's
   qwen_prompted retrieves exemplars from) equals an NTM question after normalisation (the decoder's
   own overlap rule; exp-039's decode config has no ``prompt_variant`` block, so the decoder does not
   run this check on this path).

It also records, descriptively, how many NTM questions equal their vanilla question after
normalisation (MetaQA's round trip leaves some questions unchanged; ADR 0054 reports them as a
stratum, they are not a refusal).

    python scripts/exp048_overlap_check.py --out experiments/exp-048/overlap_checks.json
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
NTM_MANIFEST = "experiments/exp-048/eval_set_manifest.json"
EVAL250_MANIFEST = "experiments/exp-039/eval_set_manifest.json"


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_lines(p: Path) -> list[str]:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pairing(ntm: dict, ev: dict) -> dict:
    """Per hop: do the NTM manifest's items equal eval250's, index for index and question hash for hash?"""
    out = {}
    for h in HOPS:
        a, b = ntm["hops"][str(h)], ev["hops"][str(h)]
        out[str(h)] = {"same_line_indices_in_order": a["line_indices_0based"] == b["line_indices_0based"],
                       "same_vanilla_question_sha256": a["vanilla_question_sha256"] == b["question_sha256"],
                       "items": len(a["line_indices_0based"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    ntm_m = json.loads((_REPO_ROOT / NTM_MANIFEST).read_text(encoding="utf-8"))
    ev_m = json.loads((_REPO_ROOT / EVAL250_MANIFEST).read_text(encoding="utf-8"))
    out: dict = {"ntm_manifest": NTM_MANIFEST, "ntm_manifest_sha256_lf": sha256_lf(_REPO_ROOT / NTM_MANIFEST),
                 "eval250_manifest": EVAL250_MANIFEST, "eval250_manifest_sha256_lf": sha256_lf(_REPO_ROOT / EVAL250_MANIFEST),
                 "pairing_with_eval250": pairing(ntm_m, ev_m),
                 "ntm_text_equal_vanilla_normalised": {str(h): ntm_m["hops"][str(h)]["text_equal_vanilla_normalised_count"]
                                                       for h in HOPS}}

    ntm_qs, files = [], {}
    for h in HOPS:
        f = resolve_path(require(paths, "datasets.metaqa_ntm250_questions_template").format(hop=h), data_root)
        qs = read_lines(f)
        got = [hashlib.sha256(q.encode("utf-8")).hexdigest() for q in qs]
        if got != ntm_m["hops"][str(h)]["question_sha256"]:
            raise SystemExit(f"{f}: questions do not match {NTM_MANIFEST} (rebuild with run.sh eval_set)")
        files[f"ntm_{h}hop_sha256_lf"] = sha256_lf(f)
        ntm_qs += qs
    out["ntm_files"] = files
    out["distinct_normalised_questions"] = len({normalize_question(q) for q in ntm_qs})

    pool_path = resolve_path(require(paths, "repo.few_shot_decompositions"), _REPO_ROOT)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    pool_qs = [it["question"] for key in ("1hop", "2hop", "3hop") for it in pool.get(key, [])]
    out["few_shot_pool"] = {"path": str(pool_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
                            "sha256_lf": sha256_lf(pool_path), "pool_questions": len(pool_qs),
                            "overlap_with_ntm": len(pool_eval_overlap(pool_qs, ntm_qs))}

    print(json.dumps(out, indent=1))
    bad = (not all(v["same_line_indices_in_order"] and v["same_vanilla_question_sha256"] and v["items"] == 250
                   for v in out["pairing_with_eval250"].values())
           or out["few_shot_pool"]["overlap_with_ntm"] or len(ntm_qs) != 750
           or out["distinct_normalised_questions"] != 750)
    if bad:
        raise SystemExit("REFUSING: the NTM set is not eval250's items in eval250's order, overlaps the few-shot "
                         "pool, or is not 750 distinct questions")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
