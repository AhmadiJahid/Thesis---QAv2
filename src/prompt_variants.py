"""Decomposer prompt variants selected by the shared config (exp-045, ADR 0051).

A shared decomposer config may carry an optional ``prompt_variant`` block. Without it the
decomposer behaves exactly as before (exp-039's MetaQA path stays byte-identical); with it:

- ``unguided_prompt_file``: a prompt file in the model folder used INSTEAD of the folder's own
  ``unguided_prompt_file``. Unguided runs only - a guided run with a variant is refused, because
  the variant was written and reviewed for the unguided prompt.
- ``few_shot_min_single_step`` (0 or 1): on the similarity few-shot path, when the top-k
  exemplars by similarity hold no single-step exemplar, the k-th (lowest-ranked) one is replaced
  by the highest-ranked single-step exemplar of the same ranking. No gold hop count is read:
  the rule applies to every query alike, and an exemplar's own step count comes from its own
  pool decomposition.
- ``assert_pool_disjoint_from_eval`` (bool): before any decoding, refuse if a few-shot pool
  question equals (after normalisation) a question the run will decompose.

Nothing in this module reads a gold answer or a gold hop count.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Sequence

VARIANT_KEYS = {"name", "unguided_prompt_file", "few_shot_min_single_step", "assert_pool_disjoint_from_eval"}
GUARANTEE_STATUSES = ("already_present", "swapped", "no_single_step_in_ranking", "not_similarity_path")


def load_prompt_variant(block: Any, *, src: str = "<config>") -> dict[str, Any] | None:
    """Validate a config's ``prompt_variant`` block; None (or absent) means no variant."""
    if block is None:
        return None
    if not isinstance(block, dict):
        raise SystemExit(f"prompt_variant in {src} must be an object, got {type(block).__name__}")
    unknown = sorted(k for k in block if k not in VARIANT_KEYS and not k.startswith("_"))
    if unknown:
        raise SystemExit(f"prompt_variant in {src} has unknown key(s) {unknown}; allowed {sorted(VARIANT_KEYS)}")
    name = block.get("name")
    prompt_file = block.get("unguided_prompt_file")
    if not isinstance(name, str) or not name.strip():
        raise SystemExit(f"prompt_variant.name in {src} must be a non-empty string")
    if not isinstance(prompt_file, str) or not prompt_file.strip() or "/" in prompt_file or "\\" in prompt_file:
        raise SystemExit(f"prompt_variant.unguided_prompt_file in {src} must be a bare file name in the model folder")
    min_single = block.get("few_shot_min_single_step", 0)
    if min_single not in (0, 1) or isinstance(min_single, bool):
        raise SystemExit(f"prompt_variant.few_shot_min_single_step in {src} must be 0 or 1, got {min_single!r}")
    disjoint = block.get("assert_pool_disjoint_from_eval", False)
    if not isinstance(disjoint, bool):
        raise SystemExit(f"prompt_variant.assert_pool_disjoint_from_eval in {src} must be true or false")
    return {
        "name": name,
        "unguided_prompt_file": prompt_file,
        "few_shot_min_single_step": int(min_single),
        "assert_pool_disjoint_from_eval": disjoint,
    }


def ensure_single_step_exemplar(
    ranked: Sequence[tuple[dict, float]],
    k: int,
    is_single_step: Callable[[dict], bool],
) -> tuple[list[tuple[dict, float]], str]:
    """The top-k of ``ranked`` (highest similarity first), with at least one single-step exemplar.

    If the top-k already holds one, it is returned unchanged ("already_present"). Otherwise the
    k-th entry is replaced by the first single-step entry further down the ranking ("swapped"),
    so the other k-1 exemplars and their order are untouched. If the ranking has no single-step
    exemplar at all, the plain top-k is returned ("no_single_step_in_ranking").
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    top = list(ranked[:k])
    if any(is_single_step(item) for item, _ in top):
        return top, "already_present"
    for item, score in ranked[k:]:
        if is_single_step(item):
            return top[:-1] + [(item, score)], "swapped"
    return top, "no_single_step_in_ranking"


def normalize_question(text: Any) -> str:
    """Case-, bracket- and whitespace-insensitive form used for the overlap check."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.replace("[", "").replace("]", "")).strip().lower()


def pool_eval_overlap(pool_questions: Iterable[str], eval_questions: Iterable[str]) -> list[str]:
    """Pool questions that equal an evaluation question after :func:`normalize_question`."""
    wanted = {normalize_question(q) for q in eval_questions}
    wanted.discard("")
    return sorted({q for q in pool_questions if normalize_question(q) in wanted})


def assert_pool_disjoint(pool_questions: Iterable[str], eval_questions: Iterable[str], *, src: str) -> int:
    """Refuse when any pool question is an evaluation question; return the pool size checked."""
    pool = list(pool_questions)
    overlap = pool_eval_overlap(pool, eval_questions)
    if overlap:
        raise SystemExit(
            f"[decomposer] REFUSING: {len(overlap)} few-shot pool question(s) in {src} are evaluation "
            f"questions of this run, e.g. {overlap[:3]}. Exemplars must come from training data only."
        )
    return len(pool)
