#!/usr/bin/env python3
"""exp-045 (ADR 0051): provenance of the MetaQA few-shot pool the decomposer retrieves from.

Asserts, and writes the counts of, three facts about ``few_shot/few_shot_decompositions.json``:

1. every pool question is a MetaQA TRAIN question (vanilla ``qa_train.txt`` of the pinned mirror
   revision exp-039 used; fetched by ``experiments/exp-045/run.sh exemplars``, sha256-checked);
2. no pool question is one of the 750 exp-039 evaluation questions (``metaqa/eval250``);
3. no pool question is in the full vanilla test split (``qa_test.txt``).

Questions are compared after ``prompt_variants.normalize_question`` (MetaQA's ``[entity]``
brackets removed, case and whitespace folded). Only counts and file hashes are written, no text.

    python scripts/exp045_exemplar_check.py --out experiments/exp-045/exemplar_provenance.json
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

TRAIN_SHA256 = {  # camazlucas/MetaQA @ f83854092893610686ab19f2038c039afa9bc643, {h}-hop/vanilla/qa_train.txt
    1: "bd2ab48b2672232785f7ed2983c892f41f2afe4f5ff4cb0e5f80e29e99b46d44",
    2: "f141e24f4d04aac7b32a9c6820ca9806bb49cabb2ca213066b992ed4f1fafeae",
    3: "5760a90c36e242b5be1304dd80a46c4c3a84f3d35ffb083276096248af144f62",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def qa_questions(p: Path) -> list[str]:
    return [ln.split("\t", 1)[0] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    pool_path = resolve_path(require(paths, "repo.few_shot_decompositions"), _REPO_ROOT)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    vanilla = resolve_path(require(paths, "datasets.metaqa_vanilla_dir"), data_root)
    eval_tpl = require(paths, "datasets.metaqa_eval250_questions_template")

    eval_qs, test_qs, train_norm, per_hop, files = [], [], set(), {}, {}
    for h in (1, 2, 3):
        tr = vanilla / f"{h}-hop" / "vanilla" / "qa_train.txt"
        te = vanilla / f"{h}-hop" / "vanilla" / "qa_test.txt"
        ev = resolve_path(eval_tpl.format(hop=h), data_root)
        got = sha256(tr)
        if got != TRAIN_SHA256[h]:
            raise SystemExit(f"{tr}: sha256 {got} != pinned {TRAIN_SHA256[h]}")
        files[f"{h}hop"] = {"qa_train_sha256": got, "qa_test_sha256": sha256(te), "eval250_sha256": sha256(ev)}
        train_norm |= {normalize_question(q) for q in qa_questions(tr)}
        test_qs += qa_questions(te)
        eval_qs += [ln for ln in ev.read_text(encoding="utf-8").splitlines() if ln.strip()]

    all_pool = []
    for key in ("1hop", "2hop", "3hop"):
        items = pool.get(key, [])
        all_pool += [it["question"] for it in items]
        per_hop[key] = {
            "exemplars": len(items),
            "in_metaqa_train": sum(normalize_question(it["question"]) in train_norm for it in items),
            "single_step_decompositions": sum(
                len([ln for ln in it["decomposition"].split("\n") if ln.strip()]) == 1 for it in items),
        }
    in_train = sum(normalize_question(q) in train_norm for q in all_pool)
    ov_eval = pool_eval_overlap(all_pool, eval_qs)
    ov_test = pool_eval_overlap(all_pool, test_qs)
    out = {"pool": str(pool_path.relative_to(_REPO_ROOT)).replace("\\", "/"), "pool_sha256": sha256(pool_path),
           "pool_questions": len(all_pool), "pool_questions_in_metaqa_train": in_train,
           "overlap_with_eval250": len(ov_eval), "eval250_questions": len(eval_qs),
           "overlap_with_vanilla_test": len(ov_test), "vanilla_test_questions": len(test_qs),
           "per_hop": per_hop, "files": files,
           "mirror": "https://huggingface.co/datasets/camazlucas/MetaQA @ f83854092893610686ab19f2038c039afa9bc643"}
    print(json.dumps(out, indent=1))
    if in_train != len(all_pool) or ov_eval or ov_test:
        raise SystemExit("REFUSING: the few-shot pool is not train-only / overlaps the evaluation data")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
