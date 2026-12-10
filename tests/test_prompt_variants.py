"""exp-045 (ADR 0051): the decomposer prompt variant (src/prompt_variants.py + run_decomposer.py).

1. Config validation and the single-step exemplar guarantee, on synthetic rankings.
2. The pool/eval overlap refusal.
3. The variant config is exp-039's MetaQA config plus the ``prompt_variant`` block only, and the
   variant prompt is exp-039's unguided prompt plus exactly one rule line; exp-039's prompt file
   is unchanged (its LF sha256 is the one exp-039's run recorded).
4. The real runner in --dry-run: the variant config selects the variant prompt and records it;
   the default config renders exactly what it rendered before (no variant key, no rule line).
5. On the real data, when present: the few-shot pool shares no question with the 750 eval
   questions (skipped without the data folder).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from prompt_variants import (  # noqa: E402
    assert_pool_disjoint,
    ensure_single_step_exemplar,
    load_prompt_variant,
    normalize_question,
    pool_eval_overlap,
)
from run_config import PATHS_CONFIG_ENV  # noqa: E402

QWEN = REPO_ROOT / "components" / "decomposer" / "models" / "qwen3_5_9b"
EXP039_PROMPT_SHA256 = "473221aaa3f24d2a63882a32445e6c3ebfcbd98eb40d7a6649490103172ff1fe"  # exp-039 qwen_prompted config.json
RULE_LINE = "- If a single lookup answers the question, write exactly one step."


def _lf(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------ 1. validation + guarantee

def test_absent_variant_is_none() -> None:
    assert load_prompt_variant(None) is None


def test_variant_validation() -> None:
    ok = load_prompt_variant({"name": "v", "unguided_prompt_file": "p.md", "few_shot_min_single_step": 1,
                              "assert_pool_disjoint_from_eval": True, "_note": "x"})
    assert ok == {"name": "v", "unguided_prompt_file": "p.md", "few_shot_min_single_step": 1,
                  "assert_pool_disjoint_from_eval": True}
    for bad in ({"name": "v"}, {"unguided_prompt_file": "p.md"},
                {"name": "v", "unguided_prompt_file": "../p.md"},
                {"name": "v", "unguided_prompt_file": "p.md", "few_shot_min_single_step": 2},
                {"name": "v", "unguided_prompt_file": "p.md", "few_shot_min_single_step": True},
                {"name": "v", "unguided_prompt_file": "p.md", "hop_count": 1}, "text"):
        with pytest.raises(SystemExit):
            load_prompt_variant(bad)


def _ex(q: str, steps: int) -> dict:
    return {"question": q, "decomposition": "\n".join(f"{i}. s{i}?" for i in range(1, steps + 1))}


def _single(ex: dict) -> bool:
    return len(ex["decomposition"].split("\n")) == 1


def test_guarantee_already_present_keeps_top_k() -> None:
    ranked = [(_ex("a", 2), 0.9), (_ex("b", 1), 0.8), (_ex("c", 3), 0.7), (_ex("d", 1), 0.6)]
    top, status = ensure_single_step_exemplar(ranked, 3, _single)
    assert status == "already_present" and top == ranked[:3]


def test_guarantee_swaps_last_for_best_single_step() -> None:
    ranked = [(_ex("a", 2), 0.9), (_ex("b", 2), 0.8), (_ex("c", 3), 0.7), (_ex("d", 3), 0.65),
              (_ex("e", 1), 0.6), (_ex("f", 1), 0.5)]
    top, status = ensure_single_step_exemplar(ranked, 3, _single)
    assert status == "swapped"
    assert [e["question"] for e, _ in top] == ["a", "b", "e"]


def test_guarantee_without_single_step_in_ranking() -> None:
    ranked = [(_ex("a", 2), 0.9), (_ex("b", 2), 0.8), (_ex("c", 3), 0.7)]
    top, status = ensure_single_step_exemplar(ranked, 3, _single)
    assert status == "no_single_step_in_ranking" and top == ranked


# ------------------------------------------------------------------ 2. overlap refusal

def test_overlap_detection_and_refusal() -> None:
    assert normalize_question("what films did [Tom Hanks] star in ") == "what films did tom hanks star in"
    assert pool_eval_overlap(["Who directed X"], ["who  directed x"]) == ["Who directed X"]
    assert assert_pool_disjoint(["Who directed X", "Who wrote Y"], ["Who starred in Z"], src="t") == 2
    with pytest.raises(SystemExit):
        assert_pool_disjoint(["Who directed X"], ["who directed [X]"], src="t")


# ------------------------------------------------------------------ 3. configs and prompt files

def test_variant_config_differs_from_exp039_config_only_in_the_variant() -> None:
    base = json.loads((REPO_ROOT / "configs" / "decomposer_metaqa_eval250.json").read_text(encoding="utf-8"))
    var = json.loads((REPO_ROOT / "configs" / "decomposer_metaqa_eval250_single_lookup.json").read_text(encoding="utf-8"))
    strip = lambda d: {k: v for k, v in d.items() if k not in ("_note", "prompt_variant")}  # noqa: E731
    assert strip(base) == strip(var)
    assert "prompt_variant" not in base
    v = load_prompt_variant(var["prompt_variant"])
    assert v["unguided_prompt_file"] == "prompt_unguided_single_lookup.md"
    assert v["few_shot_min_single_step"] == 1 and v["assert_pool_disjoint_from_eval"] is True
    # exp-039 decoded unguided: no hop count reaches the prompt, and the variant keeps that
    assert base["guided"] is False and var["guided"] is False


def test_default_prompt_unchanged_and_variant_is_one_rule_line_more() -> None:
    default = _lf(QWEN / "prompt_unguided.md")
    assert hashlib.sha256(default.encode("utf-8")).hexdigest() == EXP039_PROMPT_SHA256
    variant = _lf(QWEN / "prompt_unguided_single_lookup.md")
    d_lines, v_lines = default.split("\n"), variant.split("\n")
    assert len(v_lines) == len(d_lines) + 1
    i = v_lines.index(RULE_LINE)
    assert v_lines[:i] + v_lines[i + 1:] == d_lines
    assert "{hop_count}" not in variant and "Hop count" not in variant
    cfg = json.loads((QWEN / "config.json").read_text(encoding="utf-8"))
    assert cfg["unguided_prompt_file"] == "prompt_unguided.md"   # the folder default is untouched


# ------------------------------------------------------------------ 4. the real runner, dry run

def _dry_run(config: str, out: Path) -> Path:
    env = dict(os.environ)
    env[PATHS_CONFIG_ENV] = "configs/smoke_paths.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "components" / "decomposer" / "run_decomposer.py"),
         "--model", "qwen3_5_9b", "--config", config, "--dry-run", "--dry-run-limit", "3",
         "--retrieval-input", str(REPO_ROOT / "tests" / "fixtures" / "retrieval" / "top20.jsonl"),
         "--allow-unpinned-eval-set", "--output-root", str(out)],
        env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run_dir,) = sorted(out.iterdir())
    return run_dir


def _prompts(run_dir: Path) -> list[str]:
    """The rendered prompt bodies (between the prompt and raw-generation markers)."""
    out = []
    for p in sorted((run_dir / "prompts_log").glob("prompt_idx*.txt")):
        text = p.read_text(encoding="utf-8")
        out.append(text.split("--- Prompt (", 1)[1].split("--- Raw generation ---", 1)[0])
    return out


def test_runner_selects_variant_only_when_configured() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="qav2-exp045-"))
    try:
        d = _dry_run("decomposer_metaqa_eval250.json", tmp / "default")
        v = _dry_run("decomposer_metaqa_eval250_single_lookup.json", tmp / "variant")
        sd = json.loads((d / "config.json").read_text(encoding="utf-8"))
        sv = json.loads((v / "config.json").read_text(encoding="utf-8"))
        assert sd["prompt_file"] == "prompt_unguided.md" and "prompt_variant" not in sd
        assert "prompt_variant_pool_overlap" not in sd
        assert sv["prompt_file"] == "prompt_unguided_single_lookup.md"
        assert sv["prompt_variant"]["name"] == "single_lookup_v1"
        assert sv["prompt_variant_pool_overlap"]["overlap"] == 0
        assert sv["prompt_variant_pool_overlap"]["pool_questions_checked"] == 89
        assert sd["guided"] is False and sv["guided"] is False
        rd = json.loads((d / "results.json").read_text(encoding="utf-8"))
        rv = json.loads((v / "results.json").read_text(encoding="utf-8"))
        assert all("few_shot_single_step_guarantee" not in r for r in rd)
        assert all(r["prompt_hop_count"] is None for r in rd + rv)   # no gold hop count in any prompt
        assert all("few_shot_single_step_guarantee" in r for r in rv)
        pd, pv = _prompts(d), _prompts(v)
        assert pd and pv
        assert all(RULE_LINE not in p for p in pd) and all(RULE_LINE in p for p in pv)
        assert all("Hop count" not in p for p in pd + pv)
        # the rendered prompts differ by the rule line only (it sits in the JSON-escaped system text)
        assert [p.replace(RULE_LINE + "\\n", "") for p in pv] == pd
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ 5. real data, when present

def test_pool_disjoint_from_the_real_eval_set() -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from run_config import load_paths, require, resolve_path

    old = os.environ.pop(PATHS_CONFIG_ENV, None)
    try:
        paths = load_paths("paths.json")
    finally:
        if old is not None:
            os.environ[PATHS_CONFIG_ENV] = old
    root = Path(paths["data_root_resolved"])
    files = [resolve_path(require(paths, "datasets.metaqa_eval250_questions_template").format(hop=h), root)
             for h in (1, 2, 3)]
    if not all(f.exists() for f in files):
        pytest.skip("MetaQA eval250 files not present (data folder absent)")
    eval_qs = [ln for f in files for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(eval_qs) == 750
    pool = json.loads((REPO_ROOT / "few_shot" / "few_shot_decompositions.json").read_text(encoding="utf-8"))
    pool_qs = [it["question"] for k in ("1hop", "2hop", "3hop") for it in pool[k]]
    assert assert_pool_disjoint(pool_qs, eval_qs, src="few_shot_decompositions.json") == 89
