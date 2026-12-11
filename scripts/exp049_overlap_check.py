#!/usr/bin/env python3
"""exp-049 (ADR 0055): pool' vs the evaluation questions, before any decode.

Asserts (exit non-zero otherwise) and writes the counts of:

1. the pool' file on disk is the pinned build (``configs/metaqa_pool_ntm_train.json`` output_sha256) and
   holds the vanilla pool's 89 items, hop for hop, with the same decompositions;
2. the NTM set on disk is exp-048's committed build and eval250 on disk is exp-039's (question sha256s);
3. no pool' question and no vanilla pool question equals one of the 750 NTM questions or one of their 750
   vanilla (eval250) forms, after ``prompt_variants.normalize_question``.

Also reported, not asserted: pool' questions equal to any question of the full vanilla or NTM test split
(``qa_test.txt``; pool' is train, so expected 0). Only counts and hashes are written, no text.

    python scripts/exp049_overlap_check.py --out experiments/exp-049/overlap_checks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_metaqa_eval_set import parse_line  # noqa: E402
from prompt_variants import normalize_question, pool_eval_overlap  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
NTM_MANIFEST = "experiments/exp-048/eval_set_manifest.json"
EVAL250_MANIFEST = "experiments/exp-039/eval_set_manifest.json"
POOL_CONFIG = "metaqa_pool_ntm_train.json"


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_lines(p: Path) -> list[str]:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pool_questions(pool: dict) -> list[str]:
    return [it["question"] for key in ("1hop", "2hop", "3hop") for it in pool.get(key, [])]


def same_items(pool: dict, prime: dict) -> bool:
    """pool' = the vanilla pool's items, hop for hop and in order, with the same decompositions."""
    return all(len(pool[k]) == len(prime[k]) and
               [it["decomposition"] for it in pool[k]] == [it["decomposition"] for it in prime[k]]
               for k in ("1hop", "2hop", "3hop"))


def load_set(paths: dict, data_root: Path, key: str, manifest: dict, sha_field: str, label: str) -> list[str]:
    qs = []
    for h in HOPS:
        f = resolve_path(require(paths, f"datasets.{key}").format(hop=h), data_root)
        got = read_lines(f)
        if [hashlib.sha256(q.encode("utf-8")).hexdigest() for q in got] != manifest["hops"][str(h)][sha_field]:
            raise SystemExit(f"{f}: questions do not match the committed {label} manifest")
        qs += got
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    pcfg = load_config(POOL_CONFIG)
    pool_path = resolve_path(require(paths, "repo." + require(pcfg, "pool_key")), _REPO_ROOT)
    prime_path = resolve_path(require(paths, "repo." + require(pcfg, "output_pool_key")), _REPO_ROOT)
    if not prime_path.exists():
        raise SystemExit(f"{prime_path} missing: build it first (run.sh pool)")
    prime_sha = hashlib.sha256(prime_path.read_bytes()).hexdigest()
    if prime_sha != require(pcfg, "output_sha256"):
        raise SystemExit(f"{prime_path}: sha256 {prime_sha} != pinned {pcfg['output_sha256']} (rebuild: run.sh pool)")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    prime = json.loads(prime_path.read_text(encoding="utf-8"))

    ntm_m = json.loads((_REPO_ROOT / NTM_MANIFEST).read_text(encoding="utf-8"))
    ev_m = json.loads((_REPO_ROOT / EVAL250_MANIFEST).read_text(encoding="utf-8"))
    ntm_qs = load_set(paths, data_root, "metaqa_ntm250_questions_template", ntm_m, "question_sha256", NTM_MANIFEST)
    ev_qs = load_set(paths, data_root, "metaqa_eval250_questions_template", ev_m, "question_sha256", EVAL250_MANIFEST)

    pq, vq = pool_questions(prime), pool_questions(pool)
    out: dict = {
        "pool_prime": {"path_key": pcfg["output_pool_key"], "sha256": prime_sha, "questions": len(pq),
                       "same_items_and_decompositions_as_vanilla_pool": same_items(pool, prime),
                       "distinct_normalised_questions": len({normalize_question(q) for q in pq}),
                       "equal_to_vanilla_pool_question_normalised": sum(
                           normalize_question(a) == normalize_question(b) for a, b in zip(pq, vq))},
        "vanilla_pool": {"path_key": pcfg["pool_key"], "sha256_lf": sha256_lf(pool_path), "questions": len(vq)},
        "eval_sets": {"ntm_manifest": NTM_MANIFEST, "eval250_manifest": EVAL250_MANIFEST,
                      "ntm_questions": len(ntm_qs), "eval250_questions": len(ev_qs)},
        "overlap": {"pool_prime_vs_ntm750": len(pool_eval_overlap(pq, ntm_qs)),
                    "pool_prime_vs_eval250": len(pool_eval_overlap(pq, ev_qs)),
                    "vanilla_pool_vs_ntm750": len(pool_eval_overlap(vq, ntm_qs)),
                    "vanilla_pool_vs_eval250": len(pool_eval_overlap(vq, ev_qs))},
    }
    test_split = {}
    for sub_key, sub in (("metaqa_vanilla_dir", "vanilla"), ("metaqa_ntm_dir", "ntm")):
        qs = []
        for h in HOPS:
            f = resolve_path(require(paths, f"datasets.{sub_key}"), data_root) / f"{h}-hop" / sub / "qa_test.txt"
            if not f.exists():
                qs = None
                break
            qs += [parse_line(ln)[0] for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        test_split[f"pool_prime_vs_full_{sub}_test"] = None if qs is None else len(pool_eval_overlap(pq, qs))
    out["reported_not_asserted"] = test_split

    print(json.dumps(out, indent=1))
    bad = (not out["pool_prime"]["same_items_and_decompositions_as_vanilla_pool"] or len(pq) != 89
           or any(out["overlap"].values()) or len(ntm_qs) != 750 or len(ev_qs) != 750)
    if bad:
        raise SystemExit("REFUSING: pool' is not the vanilla pool's items, or a pool question is an evaluation question")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
