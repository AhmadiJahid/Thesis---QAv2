#!/usr/bin/env python3
"""exp-049 (ADR 0055): what pool' changes in the few-shot retrieval, before any decode (descriptive).

Replays the decoder's similarity few-shot selection (``run_decomposer.py``: the query masked by the masker
built from ``configs/masking.json``, ``pool_embeddings.get_decomposer_pool_embeddings`` over the pool's
``masked`` field, ``top_k_similar_decomposer`` with the query as ``exclude_question``, k = 3) for the 750
NTM questions and the 750 eval250 questions, once with the vanilla pool and once with pool', and counts
per set x hop: items whose 3 exemplars (as pool positions) differ, in order or as a set; mean top-1
similarity; the items whose whole prompt is identical under both pools (the same 3 exemplar texts in the
same order: only the 22 pool items whose NTM text equals the vanilla text can make this happen), listed by
0-based position in the set's hop file, which the report uses as a decode-reproducibility control; and items for which self-exclusion fires because the masked query equals a pool item's
``masked`` text (the decoder drops such an exemplar). Embeddings go to a temporary cache dir, so the
decoder's own cache is never touched. Counts only, no text.

``--masking-only`` skips the encoder (no sentence-transformers needed) and reports only the masked-text
equality counts.

    python scripts/exp049_retrieval_preview.py --out runs/exp-049/retrieval_preview.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from run_config import load_config, load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
K = 3   # exp-039 qwen_prompted: few_shot.k (experiments/exp-039/run_configs/qwen_prompted.json)
SETS = {"ntm": "metaqa_ntm250_questions_template", "van": "metaqa_eval250_questions_template"}


def norm(s: str) -> str:   # pool_embeddings._normalize_for_exclusion
    return " ".join(str(s).strip().lower().split())


def build_mask_fn(paths: dict, data_root: Path):
    from entity_masking import build_masker_from_config
    cfg = load_config(require(load_config("decomposer_metaqa_ntm250.json"), "masking_config"))
    kb = resolve_path(require(paths, "datasets." + require(cfg, "kb_path_key")), data_root)
    corpus = ([resolve_path(p, data_root) for p in require(cfg, "corpus_data_paths")]
              + [resolve_path(p, _REPO_ROOT) for p in require(cfg, "corpus_repo_paths")])
    return build_masker_from_config(cfg, kb_path=kb, corpus_paths=corpus, corpus_root=data_root)


def all_items(pool: dict) -> list[dict]:
    return [it for k in ("1hop", "2hop", "3hop") for it in pool.get(k, [])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--masking-only", action="store_true")
    args = ap.parse_args()

    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    pcfg = load_config("metaqa_pool_ntm_train.json")
    pool_paths = {"vanilla": resolve_path(require(paths, "repo." + pcfg["pool_key"]), _REPO_ROOT),
                  "prime": resolve_path(require(paths, "repo." + pcfg["output_pool_key"]), _REPO_ROOT)}
    pools = {k: all_items(json.loads(p.read_text(encoding="utf-8"))) for k, p in pool_paths.items()}
    masked_sets = {k: {norm(it["masked"]) for it in v} for k, v in pools.items()}
    mask_fn = build_mask_fn(paths, data_root)
    queries = {s: {h: [ln.strip() for ln in resolve_path(require(paths, f"datasets.{key}").format(hop=h), data_root)
                       .read_text(encoding="utf-8").splitlines() if ln.strip()] for h in HOPS}
               for s, key in SETS.items()}

    emb = {}
    if not args.masking_only:
        from pool_embeddings import get_decomposer_pool_embeddings, top_k_similar_decomposer
        model_id = require(load_config("decomposer_metaqa_ntm250.json"), "embed_models.e5-small")
        for k, p in pool_paths.items():
            with tempfile.TemporaryDirectory() as tmp:
                emb[k] = get_decomposer_pool_embeddings(p, cache_dir=Path(tmp), model_id=model_id)

    out: dict = {"k": K, "masking_only": args.masking_only, "sets": {}}
    for s in SETS:
        out["sets"][s] = {}
        for h in HOPS:
            qs = queries[s][h]
            masked = [mask_fn(q) for q in qs]
            rec = {"n": len(qs),
                   "masked_query_equals_a_pool_masked": {k: sum(norm(m) in masked_sets[k] for m in masked)
                                                         for k in pools}}
            if emb:
                top = {}
                for k, (items, e, model) in emb.items():
                    pos = {id(it): i for i, it in enumerate(items)}
                    top[k] = [top_k_similar_decomposer(m, items, e, model, model_id=model_id, k=K, exclude_question=q)
                              for q, m in zip(qs, masked)]
                    top[k] = [([pos[id(it)] for it, _ in r], r[0][1] if r else None) for r in top[k]]
                pairs = list(zip(top["vanilla"], top["prime"]))
                # the few-shot block of the prompt is identical iff the same exemplar texts come in the same order
                text = {k: [tuple((emb[k][0][i]["question"], emb[k][0][i]["decomposition"]) for i in r[0]) for r in v]
                        for k, v in top.items()}
                same = [i for i, (a, b) in enumerate(zip(text["vanilla"], text["prime"])) if a == b]
                rec["prompt_identical_items_0based"] = same
                rec["prompt_identical"] = len(same)
                rec["exemplar_positions_differ_in_order"] = sum(a[0] != b[0] for a, b in pairs)
                rec["exemplar_positions_differ_as_set"] = sum(set(a[0]) != set(b[0]) for a, b in pairs)
                rec["mean_top1_similarity"] = {k: sum(x[1] for x in v) / len(v) for k, v in top.items()}
            out["sets"][s][str(h)] = rec
    print(json.dumps(out, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
