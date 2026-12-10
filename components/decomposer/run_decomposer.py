#!/usr/bin/env python3
"""Decomposer component: split a question into single-hop sub-questions.

One runner for every model. v1 kept four copies of ``decomposer.py``: two were
byte-identical (a plain prompt with inline examples, no retrieval), one added
similarity/reranked few-shot selection and quantization, and one added a chat
template with ``enable_thinking=False`` plus ``<think>`` stripping. Those
differences are now fields in ``components/decomposer/models/<model>/config.json``.
Guided prompts stay per-model and byte-identical to v1; the two ``prompt_unguided.md``
files are **not** v1's any more - they are derived from their guided sibling by removing the
hop-bearing lines, which is what makes the conditions comparable (see ADR 0013).

Usage::

    python components/decomposer/run_decomposer.py --model mistral_7b_instruct \\
        --retrieval-input runs/pool_sweep/biencoder_top5/<cell>/top5_biencoder.jsonl
    python components/decomposer/run_decomposer.py --model qwen2_5_3b --dry-run
    python components/decomposer/run_decomposer.py --model mistral_7b_instruct \\
        --config decomposer_musique.json --condition unguided_capped \\
        --retrieval-input <the pinned top-5 JSONL over the 600 questions of ADR 0007>

``--config decomposer_musique.json`` runs the pinned MuSiQue evaluation set (ADR 0007) and
carries a ``conditions`` block: ``unguided``, ``oracle_guided`` (gold hop count in the
prompt), ``unguided_capped`` (no hop count, generation stopped at N step lines) and
``router_guided`` (the hop count comes from a router predictions file, joined by query id -
issue #27's with-router arm; run it with ``--hop-predictions <router run>/predictions.jsonl``).
All of them share model, seed, retrieval and decoding; only the prompt's hop information and
the step-line budget differ. That claim is enforced, not asserted in prose: the unguided prompt
must be the guided prompt with its hop-bearing lines removed and nothing else changed
(``unguided_prompt_must_equal_guided_minus_hop_lines``), so the arms cannot differ in a
second way. The unguided arms therefore need a model folder that ships an
``unguided_prompt_file``; ``qwen2_5_3b`` and ``phi_4_mini_instruct`` cannot run them.

    # the fine-tuned arm (issue #13): a LoRA adapter on the same base model, zero-shot.
    # --no-few-shot is not optional here - see check_adapter_few_shot_combination.
    python components/decomposer/run_decomposer.py --model mistral_7b_instruct \\
        --adapter runs/finetune_decomposer/pool_2000/mistral_7b_instruct/<run>/adapter \\
        --no-few-shot --retrieval-input <the evaluation-set query file>

An adapter run is checked against the training run's own record before anything is loaded:
the prompt it renders must be the prompt the adapter was trained on (guided flag, prompt
file, prompt style, few-shot examples - :func:`check_adapter_prompt_parity`), and the base
model the adapter names must be the base model this run loads
(:func:`assert_adapter_base_model`). Both are refusals, because both would otherwise produce
numbers that silently answer a different question.

Every run writes a config snapshot, a metrics JSON and a run note, and asserts the
model's parameter count against the ceiling in ``configs/model_limits.json`` (with a LoRA
adapter attached, the count asserted is the base plus the adapter).

Every run also reports **cost next to quality**: per row, the prompt tokens, the completion
tokens and the generation latency; in the metrics JSON, the per-query means and medians.
That is what makes a prompting-versus-fine-tuning comparison a cost/quality comparison
instead of a quality-only one. On a ``--dry-run`` nothing is generated, so those numbers are
recorded as unmeasured rather than as zero.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from count_first import (  # noqa: E402
    CountFirstParse,
    format_count_line,
    insert_instruction_line,
    parse_count_first,
    summarize_count_first,
)
from anchor_set import (  # noqa: E402
    ANCHOR_PROMPT_PREFIX,
    AnchorSetError,
    anchor_prompt_filename,
    load_anchor_ids_for_logging,
)
from hop_matching import HOP_SOURCES, load_predicted_hops  # noqa: E402
from model_size import assert_within_ceiling, load_limits, unasserted_note  # noqa: E402
from run_artifacts import git_provenance, now_iso, run_id, write_run_artifacts  # noqa: E402
from run_config import (  # noqa: E402
    data_path,
    load_config,
    load_paths,
    optional,
    require,
    resolve_path,
    runs_path,
)
from prompt_variants import (  # noqa: E402
    assert_pool_disjoint,
    ensure_single_step_exemplar,
    load_prompt_variant,
)
from seeding import new_rng, set_global_seed  # noqa: E402
from step_lines import (  # noqa: E402
    completed_step_line_count,
    post_process_generation,
    split_step_lines,
    step_line_count,
    trim_to_step_lines,
    with_scaffold_truncate_markers,
)

_ID_HOP_RX = re.compile(r"^(?P<h>\d+)hop")
_WS_RX = re.compile(r"\s+")

#: A prompt line that carries hop-count information: the ``{hop_count}`` slot itself, or
#: prose mentioning the hop count (the guided rule "The number of steps MUST equal the hop
#: count."). Removing exactly these lines from the guided prompt is the definition of the
#: unguided prompt (Jahid's plan, prompt 4: three conditions, "everything else held
#: identical", unguided = "no hop count in the prompt").
_HOP_LINE_RX = re.compile(r"\{hop_count\}|hop[\s_-]*count", re.IGNORECASE)

#: Clause boundaries inside one prompt line, used to catch a line that mixes a hop
#: instruction with an unrelated one (see :func:`mixed_hop_lines`).
_CLAUSE_SPLIT_RX = re.compile(r"[.;:,]|\band\b|\bbut\b", re.IGNORECASE)
#: A "real word": two or more letters. A clause of digits or punctuation only (the
#: value half of "Hop count: 3") carries no instruction, so it is not a second one.
_WORD_RX = re.compile(r"[A-Za-z]{2,}")

#: Keys a ``conditions.<name>`` block may carry. Deliberately short: the conditions of an
#: experiment arm differ only in what the prompt says about the hop count and in the
#: step-line budget. Model, seed and decoding are shared, so no condition can move them.
#: ``hop_source`` belongs here for the same reason ``guided`` does - it says *which* hop
#: count the prompt carries (the gold depth, or a router's prediction), which is exactly
#: what separates the oracle-guided arm from the router-guided one (issue #27).
#: ``count_first`` (exp-037) belongs here for the same reason: it changes only what the prompt
#: says about the hop count - the model is asked to STATE its own count before the steps -
#: and how that statement is read back off the output. Absent means off, which is every
#: condition that existed before it, so their prompts are byte-identical to before
#: (tests/test_count_first.py checks that against golden hashes).
_CONDITION_KEYS = frozenset(
    {"guided", "stop_after_step_lines", "hop_source", "count_first", "_note"}
)


# --------------------------------------------------------------------------- IO


def load_questions(file_path: Path) -> list[str]:
    if not file_path.exists():
        print(f"Warning: {file_path} not found.")
        return []
    with file_path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_question_items(
    file_path: Path, *, questions_format: str, question_field: str, id_field: str
) -> list[dict]:
    """Read one question source file into ``{query_id, question}`` items.

    ``lines`` is the MetaQA plain-text format (one question per line, no ids); ``jsonl``
    is the MuSiQue format (one JSON object per line, with an id that downstream evaluation
    joins on). A malformed JSONL row is an error, not a silent skip: the evaluation set is
    pinned (ADR 0007) and a dropped row would change what a condition was measured on.
    """
    if questions_format == "lines":
        return [{"query_id": None, "question": q} for q in load_questions(file_path)]
    if questions_format != "jsonl":
        raise SystemExit(
            f"unknown questions_format {questions_format!r} (expected 'lines' or 'jsonl')"
        )
    if not file_path.exists():
        raise SystemExit(f"question file not found: {file_path}")
    items: list[dict] = []
    for lineno, row in enumerate(load_jsonl(file_path), start=1):
        question = row.get(question_field)
        if not isinstance(question, str) or not question.strip():
            raise SystemExit(
                f"{file_path}:{lineno} has no usable {question_field!r} field "
                f"(got {row.get(question_field)!r})"
            )
        items.append({"query_id": row.get(id_field), "question": question.strip()})
    if not items:
        raise SystemExit(f"no rows in question file: {file_path}")
    return items


def resolve_condition(cfg: dict, requested: str | None) -> tuple[str | None, dict]:
    """Pick the named condition out of the config's ``conditions`` block.

    A config without a ``conditions`` block (MetaQA's) behaves exactly as before. A config
    with one must name a default in ``condition``; ``--condition`` overrides it.
    """
    conditions = optional(cfg, "conditions")
    name = requested if requested is not None else optional(cfg, "condition")
    src = cfg.get("_config_path", "<config>")

    if conditions is None:
        if name:
            raise SystemExit(
                f"--condition {name!r} was given but {src} has no 'conditions' block"
            )
        return None, {}
    if not isinstance(conditions, dict) or not conditions:
        raise SystemExit(f"'conditions' in {src} must be a non-empty object")
    if not name:
        raise SystemExit(
            f"{src} has a 'conditions' block but no default 'condition'; "
            f"set one or pass --condition (available: {sorted(conditions)})"
        )
    if name not in conditions:
        raise SystemExit(f"unknown condition {name!r} in {src} (available: {sorted(conditions)})")
    block = conditions[name]
    if not isinstance(block, dict):
        raise SystemExit(f"condition {name!r} in {src} must be an object")
    unknown = sorted(set(block) - _CONDITION_KEYS)
    if unknown:
        raise SystemExit(
            f"condition {name!r} in {src} sets {unknown}, which a condition may not set. "
            f"Allowed: {sorted(_CONDITION_KEYS)}. Model, seed and decoding are shared across "
            "conditions on purpose - moving one of them in a single arm would make the arms "
            "incomparable."
        )
    return name, dict(block)


def resolve_guided(
    cli_guided: bool | None, condition_name: str | None, condition: dict, cfg: dict
) -> bool:
    """Resolve the guided flag: CLI, then the condition, then the config default.

    A named condition that fixes ``guided`` may **not** be overridden from the CLI. The
    condition name is what the snapshot, the metrics and the log entry record, so an
    overridden arm would be filed under a label it did not run.
    """
    if cli_guided is not None:
        if "guided" in condition and bool(condition["guided"]) != bool(cli_guided):
            raise SystemExit(
                f"--guided contradicts condition {condition_name!r}, which sets "
                f"guided={bool(condition['guided'])}. Select the condition that encodes the "
                "arm you want instead of overriding it: the run would otherwise be recorded "
                f"as {condition_name!r} while running the other arm's prompt."
            )
        return bool(cli_guided)
    if "guided" in condition:
        return bool(condition["guided"])
    return bool(require(cfg, "guided"))


def resolve_hop_source(
    condition_name: str | None,
    condition: dict,
    cfg: dict,
    *,
    guided: bool,
    cli_predictions: str | None,
) -> dict[str, Any]:
    """Where a guided arm's hop count comes from: the gold depth, or a router's prediction.

    ``gold`` is every arm that existed before issue #27: the query's gold hop depth, parsed
    from its id on the retrieval path or taken from the per-hop file it was read from.
    ``predictions`` is the router-guided arm: the hop count comes from a router predictions
    JSONL, joined by **query id** (:func:`join_predicted_hops`). The two arms then differ in
    where the number came from and in nothing else, which is what makes a with-router versus
    without-router comparison a comparison.

    Five refusals, all of them a run that would otherwise be filed under the wrong label:

    - an unimplemented hop source (not silently treated as ``gold``), including a condition
      that sets ``hop_source`` to null;
    - ``predictions`` in an **unguided** arm - no hop count reaches the prompt at all there,
      so the run would be the unguided arm wearing the router's name;
    - ``predictions`` with ``few_shot_exemplar_hop_count`` ``"query"``, which would stamp the
      *prediction* on every exemplar (ADR 0013's defect, with a prediction for a gold depth);
    - ``predictions`` with no file named;
    - ``--hop-predictions`` passed to a ``gold`` arm - the file would be ignored, and the
      run recorded as the oracle while the operator believed it routed.

    Returns the record for the run's config snapshot and metrics.
    """
    src = cfg.get("_config_path", "<config>")
    # An explicit null in a condition is refused rather than falling through to the config's
    # default: "hop_source": null reads as "this arm names no source", and silently running
    # it as the gold arm would file a routed arm's label on an oracle run (PR #43 review, N4).
    if "hop_source" in condition:
        source = condition["hop_source"]
        if not isinstance(source, str) or not source:
            raise SystemExit(
                f"condition {condition_name!r} in {src} sets 'hop_source' to {source!r}. A "
                f"condition that names a hop source must name one of {list(HOP_SOURCES)}; "
                f"remove the key to inherit the config's default ({require(cfg, 'hop_source')!r})."
            )
    else:
        source = require(cfg, "hop_source")
    if source not in HOP_SOURCES:
        raise SystemExit(
            f"hop_source={source!r} is not one of {list(HOP_SOURCES)} (config: {src}, "
            f"condition: {condition_name!r}). A hop source that is not implemented is "
            f"refused rather than treated as 'gold'."
        )
    record: dict[str, Any] = {
        "source": source,
        "condition": condition_name,
        "predictions_file": None,
        "predictions_file_sha256": None,
        "id_field": require(cfg, "hop_predictions.id_field"),
        "hop_field": require(cfg, "hop_predictions.hop_field"),
    }
    if source == "gold":
        if cli_predictions:
            raise SystemExit(
                f"--hop-predictions {cli_predictions!r} was given, but this run's hop source "
                f"is 'gold' (condition {condition_name!r} in {src}), so the file would be "
                f"ignored and the run recorded as the oracle arm. Select the condition whose "
                f"hop_source is 'predictions' (the router-guided arm), or drop the flag."
            )
        record["note"] = (
            "the query's gold hop depth (from its id on the retrieval path, or from the "
            "per-hop file it was read from) - never a prediction"
        )
        return record
    if not guided:
        raise SystemExit(
            f"hop_source 'predictions' in an unguided arm (condition {condition_name!r} in "
            f"{src}): an unguided prompt carries no hop count at all, so the router's "
            f"predictions would never reach the model and the run would be the unguided arm "
            f"under the router's label. Set guided true for this condition, or use "
            f"hop_source 'gold'."
        )
    exemplar_hop_mode = require(cfg, "few_shot_exemplar_hop_count")
    if exemplar_hop_mode == "query":
        raise SystemExit(
            f"hop_source 'predictions' (condition {condition_name!r}) with "
            f"few_shot_exemplar_hop_count 'query' in {src}: that mode stamps the QUERY's hop "
            f"count on every few-shot exemplar, so the router's prediction would be printed "
            f"above k exemplars it does not describe - the ADR 0013 defect Jahid's 2026-08-19 "
            f"decision removed, with a prediction in place of the gold depth. Use "
            f"'exemplar_gold' (each exemplar states its own gold step count) for a routed "
            f"arm. Refused for the config combination whether or not few-shot examples are "
            f"switched on for a given run, so the combination cannot reach a prompt at all."
        )
    file_value = cli_predictions or optional(cfg, "hop_predictions.file")
    if not file_value:
        raise SystemExit(
            f"hop_source 'predictions' (condition {condition_name!r}) needs a predictions "
            f"file: pass --hop-predictions, or set 'hop_predictions.file' in {src}. Without "
            f"it the router-guided arm would silently become the oracle-guided one.\n"
            f"The file is a JSONL, one object per query, carrying the fields named by "
            f"'hop_predictions.id_field' / 'hop_predictions.hop_field' (ADR 0022 item 5); "
            f"components/router/run_router.py writes exactly that shape."
        )
    record["predictions_file"] = str(file_value)
    record["note"] = (
        "the hop count in the prompt is the router's prediction for that query id, which "
        "overrides the gold depth even when the two disagree - that disagreement is the "
        "behaviour under test"
    )
    return record


def join_predicted_hops(
    rows: list[dict],
    predicted: dict[str, int],
    *,
    predictions_path: Path,
    id_field: str,
) -> dict[str, Any]:
    """Set each row's prompt hop count from the router's prediction, joined by query id.

    Mutates ``rows`` in place: ``hop_count`` (the number the prompt states) becomes the
    prediction, while ``gold_hop_count`` is left alone - the per-hop reporting and the pinned
    evaluation-set assertion are counted on the gold depth, so a router that predicts 3 for a
    2-hop question must not move that question into the 3-hop row of the results table.

    Nothing falls back, for ADR 0022 item 3's reason: a query with no prediction is not an
    oracle-guided query, and a run that mixed the two would be neither arm. A row with no
    query id cannot be joined at all, and both refusals name the offenders.

    Returns the record for the run's config snapshot and metrics, including how often the
    prediction agreed with the gold depth (a count, not a claim: the router's own accuracy is
    measured in its own run).
    """
    no_id = [str(i) for i, row in enumerate(rows) if not str(row.get("query_id") or "").strip()]
    if no_id:
        raise SystemExit(
            f"{len(no_id)} of {len(rows)} rows have no query id, so the router's predictions "
            f"cannot be joined onto them (row indices: {_sample(no_id)}). The router-guided "
            f"arm needs a question source that carries ids (questions_format 'jsonl', or a "
            f"retrieval input whose rows carry 'query_id')."
        )
    missing = [
        str(row["query_id"]).strip()
        for row in rows
        if str(row["query_id"]).strip() not in predicted
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(rows)} queries have no prediction in {predictions_path} "
            f"(joined on {id_field!r}): {_sample(missing)}. The predictions file must cover "
            f"every query in the run; a missing one is not a gold-guided query, and filling "
            f"it in from the gold depth would make this arm a blend of two conditions."
        )
    agreed = 0
    for row in rows:
        hop = int(predicted[str(row["query_id"]).strip()])
        if hop == row["gold_hop_count"]:
            agreed += 1
        row["hop_count"] = hop
    unused = sorted(set(predicted) - {str(r["query_id"]).strip() for r in rows})
    return {
        "rows_joined": len(rows),
        "predictions_in_file": len(predicted),
        "predictions_unused": len(unused),
        "rows_agreeing_with_gold_hop": agreed,
        "rows_disagreeing_with_gold_hop": len(rows) - agreed,
        "agreement_note": (
            "a count over the rows of this run, not the router's accuracy: the router's own "
            "run measures that on its own evaluation set"
        ),
    }


def resolve_step_line_cap(condition_name: str | None, condition: dict) -> int | None:
    """The condition's step-line budget, or None when the arm is uncapped."""
    cap = condition.get("stop_after_step_lines")
    if cap is None:
        return None
    cap = int(cap)
    if cap <= 0:
        raise SystemExit(
            f"condition {condition_name!r}: stop_after_step_lines must be positive, got {cap}"
        )
    return cap


def resolve_count_first(
    condition_name: str | None,
    condition: dict,
    *,
    guided: bool,
    stop_after_step_lines: int | None,
) -> dict | None:
    """The condition's count-first settings, or None when the arm is not count-first.

    A count-first arm (exp-037; the memo at the repo root, C1.3) shows each exemplar's
    decomposition with a first line ``[N hops]`` (N = that exemplar's own gold step count),
    adds ONE rule line to the prompt asking for that line, and strips the line the model
    writes before its steps are scored. The count the model writes is its own prediction.

    Refused combinations, because each would make the arm something other than "the
    unguided arm plus a self-stated count":

    - a guided arm (the prompt would carry the gold or a router's count as well),
    - a step-line cap (the cap's stopper would count the count line as a step),

    and, checked later in ``main`` where the facts are known, a run with no few-shot block
    (the format would never be demonstrated) and an adapter run.
    """
    block = condition.get("count_first")
    if block is None or block is False:
        return None
    src = f"condition {condition_name!r}"
    if not isinstance(block, dict):
        raise SystemExit(
            f"{src}: count_first must be an object with 'instruction' and 'insert_after', "
            f"got {block!r}"
        )
    unknown = sorted(set(block) - {"instruction", "insert_after", "_note"})
    if unknown:
        raise SystemExit(f"{src}: count_first sets unknown key(s) {unknown}")
    for key in ("instruction", "insert_after"):
        if not isinstance(block.get(key), str) or not block[key].strip():
            raise SystemExit(f"{src}: count_first.{key} must be a non-empty string")
    if guided:
        raise SystemExit(
            f"{src}: count_first is refused in a guided arm - the prompt would then carry a "
            "hop count from outside the model as well as the model's own."
        )
    if stop_after_step_lines:
        raise SystemExit(
            f"{src}: count_first is refused with stop_after_step_lines - the step-line "
            "stopper would count the '[N hops]' line as a step."
        )
    return {"instruction": block["instruction"], "insert_after": block["insert_after"]}


def hop_bearing_lines(template: str) -> list[str]:
    """Every line of ``template`` that mentions the hop count (see :data:`_HOP_LINE_RX`)."""
    return [ln for ln in template.splitlines() if _HOP_LINE_RX.search(ln)]


def mixed_hop_lines(template: str) -> list[str]:
    """Hop-bearing lines that ALSO carry instruction text unrelated to the hop count.

    Why this is a refusal rather than a heuristic: :func:`derive_unguided_template` removes
    whole lines, so a compound line like ``"- The number of steps MUST equal the hop count.
    Output ONLY the steps."`` would silently take "Output ONLY the steps." out of the
    unguided prompt - a second difference between the arms that the byte-equality guard
    cannot see, because it compares against the same faulty derivation.

    The rule: split a hop-bearing line into clauses on ``. ; : ,`` and on " and "/" but ",
    and require every clause that contains a real word (two or more letters) to mention the
    hop count. Both prompts in the repo pass: "- The number of steps MUST equal the hop
    count." is one clause, and "Hop count: {hop_count}" splits into a hop-bearing key and a
    value with no word in it. It is a line-shape check, not language understanding: an editor
    who needs a compound rule splits it across two lines.
    """
    offenders: list[str] = []
    for line in hop_bearing_lines(template):
        clauses = _CLAUSE_SPLIT_RX.split(line)
        for clause in clauses:
            words = _WORD_RX.findall(clause)
            if not words:
                continue
            if not _HOP_LINE_RX.search(clause):
                offenders.append(line)
                break
    return offenders


def derive_unguided_template(guided_template: str) -> str:
    """The unguided prompt, by construction: the guided prompt minus its hop-bearing lines.

    Byte-preserving for every other line, line endings included - the two files differ only
    by the removed lines. Nothing is added in their place: an instruction that only the
    unguided arm sees (v1's "Decompose into the minimal number of atomic steps.") would be
    a second difference between the arms, and then a quality gap could not be attributed to
    the hop count.

    Whole lines go, so a line that mixes a hop reference with another instruction cannot be
    derived from safely; :func:`assert_unguided_is_guided_minus_hop_lines` refuses such a
    guided prompt (see :func:`mixed_hop_lines`).
    """
    return "".join(
        ln for ln in guided_template.splitlines(keepends=True) if not _HOP_LINE_RX.search(ln)
    )


def assert_unguided_prompt_omits_hop_count(
    template: str, *, prompt_path: Path, model: str, config_src: str
) -> None:
    """Refuse an unguided run whose prompt still carries hop-count information.

    Two ways it can: a model folder with no ``unguided_prompt_file`` falls back to the
    guided prompt, where ``{hop_count}`` is filled with ``unguided_hop_placeholder`` (the
    prompt then reads "Hop count: Unknown" under a rule saying the step count must equal
    the hop count - neither arm); or an unguided prompt could hardcode a hop line with no
    placeholder in it, which a ``{hop_count}``-only check would miss. Both are refused when
    the config sets ``unguided_prompt_must_omit_hop_count``.
    """
    offending = hop_bearing_lines(template)
    if not offending:
        return
    raise SystemExit(
        f"unguided run, but the prompt {prompt_path} still carries hop-count information:\n"
        + "\n".join(f"  {ln!r}" for ln in offending)
        + f"\nModel folder {model!r} either has no 'unguided_prompt_file' (so the guided "
        f"prompt was used and the hop count would be filled with the placeholder) or ships "
        f"an unguided prompt that mentions the hop count. {config_src} sets "
        "'unguided_prompt_must_omit_hop_count', which forbids both. Use a model folder whose "
        "unguided prompt is its guided prompt minus the hop-bearing lines."
    )


def assert_unguided_is_guided_minus_hop_lines(
    *,
    guided_template: str,
    unguided_template: str,
    guided_path: Path,
    unguided_path: Path,
    model: str,
    config_src: str,
) -> dict[str, Any]:
    """Refuse when the unguided prompt differs from the guided one by more than hop lines.

    The experiment's whole claim is that the arms differ in hop information only, so any
    other line-level delta - a rule dropped, a rule added, a sentence reworded - has to be
    a loud failure rather than a footnote. Returns the removed lines for the run's snapshot.

    A guided line that mixes a hop reference with an unrelated instruction is refused first:
    the derivation removes whole lines, so such a line would take a non-hop instruction out
    of the unguided prompt and the byte-equality check below could not notice.
    """
    mixed = mixed_hop_lines(guided_template)
    if mixed:
        raise SystemExit(
            f"the guided prompt {guided_path} has {len(mixed)} line(s) that mix a hop-count "
            "reference with other instruction text:\n"
            + "\n".join(f"  {ln!r}" for ln in mixed)
            + "\nThe unguided prompt is derived by removing whole hop-bearing lines, so such "
            "a line would silently drop its non-hop instruction from the unguided arm - a "
            "second difference between the arms. Split the line: put the hop-count sentence "
            "on its own line and the other instruction on another."
        )
    expected = derive_unguided_template(guided_template)
    if unguided_template == expected:
        return {
            "checked": True,
            "guided_prompt": str(guided_path),
            "unguided_prompt": str(unguided_path),
            "hop_lines_removed": hop_bearing_lines(guided_template),
        }
    diff = "\n".join(
        difflib.unified_diff(
            expected.splitlines(),
            unguided_template.splitlines(),
            fromfile=f"{guided_path.name} minus hop lines (expected)",
            tofile=f"{unguided_path.name} (on disk)",
            lineterm="",
        )
    )
    raise SystemExit(
        f"the unguided prompt of model folder {model!r} is not the guided prompt minus its "
        "hop-bearing lines.\n"
        f"  guided:   {guided_path}\n"
        f"  unguided: {unguided_path}\n"
        f"{config_src} sets 'unguided_prompt_must_equal_guided_minus_hop_lines', because the "
        "three conditions are only comparable if the prompt differs in hop information and "
        "nothing else. Residual delta:\n" + diff
    )


def apply_generation_overrides(generation: dict, overrides: dict | None, src: str) -> dict:
    """Overlay config-level decoding overrides (same for every condition) on the model's."""
    merged = dict(generation)
    if not overrides:
        return merged
    unknown = sorted(set(overrides) - set(generation))
    if unknown:
        raise SystemExit(
            f"generation_overrides in {src} sets {unknown}, which the model's generation "
            f"block does not define (has: {sorted(generation)})"
        )
    merged.update(overrides)
    return merged


def parse_hop_from_id(qid: str | None) -> int | None:
    if not qid:
        return None
    m = _ID_HOP_RX.match(qid)
    return int(m.group("h")) if m else None


# ------------------------------------------------------------------- few-shot


def decomposition_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [v.strip() for v in value if isinstance(v, str) and v.strip()]
        return "\n".join(parts)
    return ""


def normalize_for_self_exclusion(text: str | None) -> str:
    """Lowercased, whitespace-collapsed text, for deciding "this exemplar IS the query"."""
    if not isinstance(text, str):
        return ""
    return _WS_RX.sub(" ", text.strip().lower())


def is_self_example(
    candidate: dict, *, exclude_query_id: str | None, exclude_question: str | None
) -> bool:
    """True when a retrieved exemplar is the query itself (by id or by question text).

    Latent while the few-shot pool is built from MuSiQue *train* and the queries come from
    *dev*, and load-bearing the moment a pool is drawn from the same split: a query
    retrieving its own gold decomposition as an exemplar would be leakage, and it would
    show up as a quality gain, not as an error.
    """
    if exclude_query_id and str(candidate.get("pool_id") or "") == str(exclude_query_id):
        return True
    if exclude_question:
        wanted = normalize_for_self_exclusion(exclude_question)
        if wanted and normalize_for_self_exclusion(candidate.get("pool_question")) == wanted:
            return True
    return False


def examples_from_reranked_row(
    row: dict,
    mode: str,
    k: int,
    *,
    exclude_query_id: str | None = None,
    exclude_question: str | None = None,
) -> tuple[list[dict], int]:
    """Take the first k candidates of ``<mode>_top_k`` as few-shot examples.

    Candidates that are the query itself are dropped first (see :func:`is_self_example`),
    so k exemplars are still assembled from the rest of the ranked list. Returns
    ``(examples, self_excluded_count)``.

    This is *selection*, and it is always the retrieval-rank order: ``kept[:k]``, highest
    similarity first. The presentation order the prompt shows is applied once, later, in
    :func:`format_few_shot_examples` via :func:`order_few_shot_examples` - deliberately not
    here as well, because applying an ordering at both ends would cancel out on this path
    and leave the reversed arm looking exactly like the as-is one. Keeping the two apart is
    also what makes the supervisor's A5 contrast clean: the k exemplars are identical under
    every ordering, and only their order in the prompt moves.
    """
    key = f"{mode}_top_k"
    candidates = row.get(key) or []
    query_id = row.get("query_id") or row.get("id") or "<unknown>"
    kept: list[dict] = []
    self_excluded = 0
    for cand in candidates:
        if isinstance(cand, dict) and is_self_example(
            cand, exclude_query_id=exclude_query_id, exclude_question=exclude_question
        ):
            self_excluded += 1
            continue
        kept.append(cand)
    if len(kept) < k:
        raise ValueError(
            f"[decomposer] retrieval row for query_id={query_id!r} has only "
            f"{len(kept)} usable candidates under '{key}' ({len(candidates)} listed, "
            f"{self_excluded} dropped as the query itself), need at least k={k}. "
            "This usually means the similarity/rerank step produced short top-k "
            "lists. Rebuild the retrieval input with the correct k."
        )
    out: list[dict] = []
    for idx, cand in enumerate(kept[:k]):
        if not isinstance(cand, dict):
            raise ValueError(
                f"[decomposer] query_id={query_id!r} candidate {idx} in '{key}' "
                f"is not a dict: type={type(cand).__name__}"
            )
        decomp = decomposition_to_text(cand.get("pool_few_shot_decomposition_musique"))
        if not decomp:
            raise ValueError(
                f"[decomposer] query_id={query_id!r} candidate {idx} in '{key}' "
                f"(pool_id={cand.get('pool_id')!r}) is missing "
                "'pool_few_shot_decomposition_musique'. The pool is corrupt: "
                "re-run enrich_pool_decompositions.py and rebuild similarity/rerank."
            )
        out.append(
            {
                # pool_id travels with the exemplar so a refusal can name the offending row
                # (exemplar_gold_hop_count) and so the prompt log is traceable to the pool.
                "pool_id": cand.get("pool_id"),
                "question": cand.get("pool_question", ""),
                "decomposition": decomp,
            }
        )
    if len(out) != k:
        raise AssertionError(
            f"[decomposer] query_id={query_id!r} assembled {len(out)} examples but requested k={k}."
        )
    # The point of the exclusion is that no exemplar is the query; assert it rather than
    # trusting the filter above.
    for ex in out:
        if exclude_question and normalize_for_self_exclusion(
            ex["question"]
        ) == normalize_for_self_exclusion(exclude_question):
            raise AssertionError(
                f"[decomposer] query_id={query_id!r} kept an exemplar identical to the query "
                "after self-exclusion; this is a bug in examples_from_reranked_row."
            )
    return out, self_excluded


#: How the k selected few-shot exemplars are ORDERED in the prompt. Selection is unchanged by
#: this: the same k exemplars appear under every value, only their order moves. Named by the
#: supervisor on 2026-08-27 (assignment item A5, "the order is matter"): ``as_is`` is the
#: retrieval-rank order - highest similarity first - which is what every run up to exp-015 did
#: and is the default, and ``reversed`` is the same k exemplars lowest similarity first.
#: ``shuffled`` (issue #60 / ADR 0039 item 5, the H4 ordering noise floor) is the same k
#: exemplars in a seeded per-question permutation: it needs ``--ordering-seed``, and the
#: permutation depends only on (ordering seed, query id), never on row order or on the
#: decoding seed - see :func:`shuffled_permutation`.
FEW_SHOT_ORDERINGS = ("as_is", "reversed", "shuffled")

#: Orderings that take an ordering seed. Every other ordering refuses one, so a seed can
#: never be recorded for a run it did not affect.
FEW_SHOT_SEEDED_ORDERINGS = ("shuffled",)

#: Orderings whose NAME is reserved but whose implementation is deliberately absent, mapped to
#: the refusal each one prints. The supervisor named a third ordering, least-complex to
#: most-complex, but did not define "complexity"; gold hop count, question length and
#: gold-chain length were all candidates and choosing one here would be inventing methodology
#: (ADR 0032 item 5). The name is reserved so a run that asks for it fails loudly rather than
#: silently falling back to as-is, and so the eventual implementation keeps this spelling.
FEW_SHOT_ORDERINGS_RESERVED = {
    "complexity_asc": (
        "few-shot ordering 'complexity_asc' is reserved but NOT implemented: \"complexity\" "
        "is undefined pending Jahid / the supervisor (ADR 0032 item 5). The supervisor asked "
        "on 2026-08-27 for a least-complex-to-most-complex ordering without saying what "
        "complexity means - gold hop count, question length and gold-chain length were all "
        "candidates - and picking one here would invent methodology. Use 'as_is' or "
        "'reversed' until the key is defined."
    )
}


def resolve_few_shot_ordering(value: Any, *, src: str) -> str:
    """Validate a few-shot ordering, refusing the reserved and the unknown.

    ``src`` names where the value came from (a config path or ``--ordering``) so the refusal
    says which one to fix.
    """
    if not isinstance(value, str):
        raise SystemExit(
            f"few-shot ordering from {src} is {value!r} ({type(value).__name__}); expected "
            f"one of {list(FEW_SHOT_ORDERINGS)}"
        )
    if value in FEW_SHOT_ORDERINGS_RESERVED:
        raise SystemExit(f"[{src}] {FEW_SHOT_ORDERINGS_RESERVED[value]}")
    if value not in FEW_SHOT_ORDERINGS:
        raise SystemExit(
            f"unknown few-shot ordering {value!r} from {src} (expected one of "
            f"{list(FEW_SHOT_ORDERINGS)}; {sorted(FEW_SHOT_ORDERINGS_RESERVED)} is reserved "
            "but not implemented)"
        )
    return value


#: Exemplars are dicts, but the prompt-log header orders the parallel list of
#: ``(exemplar, similarity)`` pairs with the same function, so that the numbered list it
#: prints cannot drift out of step with the prompt body. Hence the element type is free.
_Exemplar = TypeVar("_Exemplar")


def check_ordering_seed(ordering: str, ordering_seed: Any, *, src: str) -> int | None:
    """Refuse a seeded ordering without a seed, and a seed with any other ordering."""
    if ordering in FEW_SHOT_SEEDED_ORDERINGS:
        if ordering_seed is None:
            raise SystemExit(
                f"[{src}] few-shot ordering {ordering!r} needs --ordering-seed <int>: the "
                "permutation is seeded per question from (ordering seed, query id), and a "
                "run without a stated seed could not be reproduced"
            )
        if isinstance(ordering_seed, bool) or not isinstance(ordering_seed, int):
            raise SystemExit(f"[{src}] --ordering-seed must be an int, got {ordering_seed!r}")
        return ordering_seed
    if ordering_seed is not None:
        raise SystemExit(
            f"[{src}] --ordering-seed {ordering_seed!r} was given with few-shot ordering "
            f"{ordering!r}, which takes no seed (only {list(FEW_SHOT_SEEDED_ORDERINGS)} do); "
            "refusing rather than recording a seed that changed nothing"
        )
    return None


def shuffled_permutation(k: int, ordering_seed: int, query_id: str) -> list[int]:
    """The ``shuffled`` ordering's permutation of ``range(k)`` for one question.

    A ``random.Random`` is seeded from the first 8 bytes of
    ``sha256("few_shot_shuffled|<ordering_seed>|<query_id>")`` - a stable function of the
    two values, NOT Python's ``hash`` (salted per process) - and shuffles ``range(k)``. So the
    permutation of a question is the same whatever position the question has in the run,
    whatever other rows exist, and whatever the decoding seed is.
    """
    material = f"few_shot_shuffled|{ordering_seed}|{query_id}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest()[:8], "big"))
    perm = list(range(k))
    rng.shuffle(perm)
    return perm


def order_few_shot_examples(
    examples: Sequence[_Exemplar],
    ordering: str,
    *,
    ordering_seed: int | None = None,
    query_id: Any = None,
) -> list[_Exemplar]:
    """Return the exemplars in presentation order. Same multiset, never a different k.

    ``as_is`` hands back the input list unchanged (retrieval-rank order, highest similarity
    first); ``reversed`` hands back the same objects in the opposite order; ``shuffled``
    hands them back in :func:`shuffled_permutation` order for (``ordering_seed``,
    ``query_id``), both required. Nothing is dropped, added or re-selected here - that is
    the property the A5 contrast rests on.

    This is the ONE implementation of the reordering in the file; the prompt-log header calls
    it too rather than reordering its own copy, so an ordering cannot be applied to the
    prompt and forgotten in the log.
    """
    ordering = resolve_few_shot_ordering(ordering, src="order_few_shot_examples")
    ordering_seed = check_ordering_seed(ordering, ordering_seed, src="order_few_shot_examples")
    if ordering == "shuffled":
        if query_id is None or not str(query_id).strip():
            raise SystemExit(
                "few-shot ordering 'shuffled' needs the question's query id (the permutation "
                "is seeded from it); this row has none"
            )
        items = list(examples)
        return [items[i] for i in shuffled_permutation(len(items), ordering_seed, str(query_id))]
    if ordering == "reversed":
        return list(examples)[::-1]
    return list(examples)


#: What the ``Hop count:`` line above each few-shot exemplar states, in a *guided* prompt.
#: ``exemplar_gold`` - the exemplar's own gold hop count, i.e. the number of steps in its own
#: gold decomposition. Jahid's decision of 2026-08-19 (issue #12) for the MuSiQue conditions.
#: ``query`` - the query's hop count on every exemplar. This is v1's behaviour, kept for the
#: MetaQA path so that path's prompts are not changed by a MuSiQue decision.
EXEMPLAR_HOP_MODES = ("exemplar_gold", "query")


def exemplar_gold_hop_count(example: dict) -> int:
    """The exemplar's own gold hop count: the step count of its gold decomposition.

    Counted with ``src/step_lines.py::split_step_lines``, the same splitter the evaluator
    scores step counts with, so "hop count 3" on an exemplar means the three steps that
    would be scored. A missing or empty decomposition is a refusal, not a fallback to the
    query's hop count: that fallback is exactly the behaviour Jahid's 2026-08-19 decision
    removed, and re-introducing it for a broken pool row would put a wrong number in the
    prompt while looking fine.
    """
    pool_id = example.get("pool_id") or example.get("id") or "<unknown pool id>"
    steps = split_step_lines(example.get("decomposition") or "")
    if not steps:
        raise SystemExit(
            f"[decomposer] few-shot exemplar {pool_id!r} has no usable gold decomposition, so "
            "its own gold hop count cannot be stated on its 'Hop count:' line "
            f"(decomposition={example.get('decomposition')!r}).\n"
            "Per Jahid's 2026-08-19 decision each exemplar's hop line carries that exemplar's "
            "own gold step count, and there is deliberately no fallback to the query's hop "
            "count. Rebuild the retrieval input / pool so every exemplar ships its gold "
            "decomposition (enrich_pool_decompositions.py fills "
            "pool_few_shot_decomposition_musique)."
        )
    return len(steps)


def select_prompt_log_paths(
    prompts_dir: Path,
    *,
    position: int,
    gold_hop: Any,
    query_id: Any,
    prompt_log_every: int,
    anchor_ids: frozenset[str],
    dry_run: bool,
) -> list[Path]:
    """Every prompt-log file this row is written to. Empty list means "do not log it".

    Two independent selectors, deliberately additive rather than exclusive:

    1. **The every-Nth sample**, unchanged in behaviour and unchanged in file name
       (``prompt_idx{position:04d}_hop{h}.txt``, ``position`` being ``i + 1``). A
       ``--dry-run`` logs every row, as it always has. Existing parity checks read these
       files by name, so nothing about them may move.
    2. **The anchor set** (ADR 0033): every row whose ``query_id`` is one of the frozen 45
       is logged *whatever position it sits at*, under a name that carries the id
       (``anchor_<query_id>_hop<h>.txt``). Position is not stable across arms - a run over
       a different retrieval artifact orders the rows differently - so the every-Nth sample
       cannot answer "show me the prompt for this item in every run", which is the question
       the anchor set exists to answer.

    An anchor row that also lands on the every-Nth boundary is written twice, to both
    names. That duplication is the point: the positional file keeps the old sample intact
    and the id-named file is what the renderer joins on.

    ``anchor_ids`` empty (``logging.anchor_ids_file: null``, which is the MetaQA config)
    disables the second selector entirely; a row with no ``query_id`` - the ``lines``
    question format has none - can never be an anchor.
    """
    paths: list[Path] = []
    if dry_run or position % prompt_log_every == 0:
        # Filed under the gold depth, so the log file names are the same across arms
        # (the router's prediction is stated inside the header instead).
        paths.append(prompts_dir / f"prompt_idx{position:04d}_hop{gold_hop}.txt")
    if anchor_ids and query_id is not None and str(query_id) in anchor_ids:
        paths.append(prompts_dir / anchor_prompt_filename(str(query_id), gold_hop))
    return paths


def format_few_shot_examples(
    examples: list[dict],
    hop_count: int | None,
    *,
    exemplar_hop_mode: str,
    ordering: str,
    ordering_seed: int | None = None,
    query_id: Any = None,
    count_first: bool = False,
) -> str:
    """Format (question, decomposition) pairs. Omit the hop line when unguided.

    In a guided prompt every exemplar gets a ``Hop count:`` line. What that number is comes
    from ``exemplar_hop_mode`` (see :data:`EXEMPLAR_HOP_MODES`), because it is a design
    decision rather than an implementation detail: v1 stamped the *query's* hop count on
    every exemplar, which meant most exemplar hop lines disagreed with the exemplar shown
    beneath them. Jahid decided on 2026-08-19 that the MuSiQue conditions state each
    exemplar's own gold hop count instead; the MetaQA path keeps v1's behaviour.

    The query's own hop line (the ``{hop_count}`` slot in the prompt template) is unaffected
    either way, and an unguided prompt has no hop line anywhere.

    ``ordering`` decides the order the exemplars are shown in (see
    :data:`FEW_SHOT_ORDERINGS`). This is the ONE place it is applied, for every few-shot
    source - reranked, bi-encoder and random alike - so that a run's ordering cannot be
    applied twice and cancel itself.

    ``count_first`` (exp-037, unguided only) puts ``[N hops]`` as the first line of each
    exemplar's decomposition, N being that exemplar's own gold step count
    (:func:`exemplar_gold_hop_count`, the evaluator's splitter) - never the query's. False,
    the default, leaves every block exactly as before.
    """
    if exemplar_hop_mode not in EXEMPLAR_HOP_MODES:
        raise SystemExit(
            f"unknown exemplar hop mode {exemplar_hop_mode!r} (expected one of "
            f"{list(EXEMPLAR_HOP_MODES)})"
        )
    if count_first and hop_count is not None:
        raise SystemExit("count_first exemplars are for unguided prompts only")
    blocks = []
    for ex in order_few_shot_examples(
        examples, ordering, ordering_seed=ordering_seed, query_id=query_id
    ):
        if hop_count is not None:
            exemplar_hop = (
                exemplar_gold_hop_count(ex)
                if exemplar_hop_mode == "exemplar_gold"
                else hop_count
            )
            block = (
                f"Hop count: {exemplar_hop}\n"
                f"Question: {ex['question']}\n"
                f"Decomposition:\n{ex['decomposition']}"
            )
        elif count_first:
            block = (
                f"Question: {ex['question']}\nDecomposition:\n"
                f"{format_count_line(exemplar_gold_hop_count(ex))}\n{ex['decomposition']}"
            )
        else:
            block = f"Question: {ex['question']}\nDecomposition:\n{ex['decomposition']}"
        blocks.append(block)
    return "\n\n".join(blocks)


def all_pool_items(few_shot_data: dict) -> list[dict]:
    out: list[dict] = []
    for key in ("1hop", "2hop", "3hop"):
        out.extend(few_shot_data.get(key, []))
    return out


def sample_few_shot_combined(
    few_shot_data: dict, n: int, rng, *, exclude_question: str | None = None
) -> list[dict]:
    """Random fallback when similarity selection is unavailable.

    Self-exclusion applies here too: the query may not appear as its own exemplar on any
    path, or the same run would leak on one code path and not another.
    """
    pool = all_pool_items(few_shot_data)
    if exclude_question:
        wanted = normalize_for_self_exclusion(exclude_question)
        pool = [
            it for it in pool if normalize_for_self_exclusion(it.get("question")) != wanted
        ]
    if len(pool) <= n:
        return pool
    return rng.sample(pool, n)


# --------------------------------------------------------------------- prompts


def split_chat_template(template: str, marker: str) -> tuple[str, str]:
    if marker not in template:
        raise SystemExit(
            f"prompt template missing required marker {marker!r}. "
            "A chat_template decomposer needs the template split into system/user halves."
        )
    system_part, user_part = template.split(marker, 1)
    return system_part.strip(), user_part.strip()


def fill_template(
    template: str,
    *,
    question: str,
    hop_count: int | None,
    few_shot_examples: str,
    unguided_hop_placeholder: str,
) -> str:
    """Fill only the placeholders the template actually contains."""
    values: dict[str, Any] = {}
    if "{question}" in template:
        values["question"] = question
    if "{few_shot_examples}" in template:
        values["few_shot_examples"] = few_shot_examples
    if "{hop_count}" in template:
        values["hop_count"] = hop_count if hop_count is not None else unguided_hop_placeholder
    if not values:
        return template
    return template.format(**values)


def build_chat_messages(
    template: str,
    *,
    marker: str,
    question: str,
    hop_count: int | None,
    few_shot_examples: str,
    unguided_hop_placeholder: str,
) -> list[dict]:
    system_tmpl, user_tmpl = split_chat_template(template, marker)
    user_msg = fill_template(
        user_tmpl,
        question=question,
        hop_count=hop_count,
        few_shot_examples=few_shot_examples,
        unguided_hop_placeholder=unguided_hop_placeholder,
    )
    return [
        {"role": "system", "content": system_tmpl},
        {"role": "user", "content": user_msg},
    ]


# ------------------------------------------------------- step-line stopping rule


class IncrementalDecoder:
    """Decode a growing generation without re-decoding the whole sequence each step.

    The stopping criterion is called once per generated token; decoding all generated ids
    every time is quadratic in the length of the output. This keeps the decoded prefix and
    only decodes the new tail. Line structure - which is all the step-line rule looks at -
    is unaffected by decoding in chunks. A shorter id list than the last call is taken as a
    new sequence and resets the cache, so one instance per batch row is safe across calls.
    """

    def __init__(self, decode: Callable[[list[int]], str]) -> None:
        self._decode = decode
        self._seen = 0
        self._text = ""

    def text(self, ids: list[int]) -> str:
        if len(ids) < self._seen:
            self._seen, self._text = 0, ""
        if len(ids) > self._seen:
            self._text += self._decode(ids[self._seen :])
            self._seen = len(ids)
        return self._text


class StepLineStopper:
    """Decide when a generation has produced ``max_step_lines`` step lines.

    Pure logic with no torch dependency so it is testable against a synthetic token
    stream: ``decode`` turns the generated token ids (prompt excluded) into text.

    The count comes from ``src/step_lines.py``, i.e. the same normalization the evaluator
    scores with, applied to the *post-processed* text: a ``<think>`` preamble or a trailing
    ``Question:`` echo must not consume part of the budget, or "8 step lines" would not be
    8 of the steps that get scored.
    """

    def __init__(
        self,
        max_step_lines: int,
        decode: Callable[[list[int]], str],
        *,
        strip_think: bool = False,
        truncate_at: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if max_step_lines <= 0:
            raise ValueError(f"max_step_lines must be positive, got {max_step_lines}")
        self.max_step_lines = int(max_step_lines)
        self.strip_think = bool(strip_think)
        self.truncate_at = list(truncate_at or [])
        self._decoder = IncrementalDecoder(decode)

    def step_lines(self, generated_ids) -> int:
        return completed_step_line_count(
            self._decoder.text(list(generated_ids)),
            strip_think=self.strip_think,
            truncate_at=self.truncate_at,
        )

    def should_stop(self, generated_ids) -> bool:
        return self.step_lines(generated_ids) >= self.max_step_lines


class StepLineCapState:
    """Whether the step-line ``StoppingCriteria`` actually fired during one generation.

    Read instead of inferred: "the decomposition has 8 steps" and "the cap cut the
    generation off at 8" are different claims, and a model that ends on exactly the cap by
    itself is not a capped generation. Only this flag can tell them apart.
    """

    def __init__(self) -> None:
        self.fired = False
        self.fired_at_step_lines: int | None = None


def make_step_line_stopping_criteria(
    tokenizer, *, prompt_len: int, max_step_lines: int, post_cfg: dict | None = None
):
    """Wrap :class:`StepLineStopper` as a ``(StoppingCriteriaList, StepLineCapState)`` pair."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    post_cfg = post_cfg or {}
    state = StepLineCapState()
    stoppers: dict[int, StepLineStopper] = {}

    def stopper_for(row: int) -> StepLineStopper:
        if row not in stoppers:
            stoppers[row] = StepLineStopper(
                max_step_lines,
                lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                strip_think=bool(post_cfg.get("strip_think")),
                truncate_at=post_cfg.get("truncate_at") or [],
            )
        return stoppers[row]

    class _StepLineCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = []
            for row, seq in enumerate(input_ids):
                stopper = stopper_for(row)
                ids = seq[prompt_len:].tolist()
                stop = stopper.should_stop(ids)
                if stop and not state.fired:
                    state.fired = True
                    state.fired_at_step_lines = stopper.step_lines(ids)
                done.append(stop)
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([_StepLineCriteria()]), state


def post_process(response: str, post_cfg: dict) -> str:
    """Strip ``<think>`` blocks and the configured tail markers (``src/step_lines.py``)."""
    return post_process_generation(
        response,
        strip_think=bool(post_cfg.get("strip_think")),
        truncate_at=post_cfg.get("truncate_at") or [],
    )


# ----------------------------------------------------------------------- model


def load_model(model_id: str, loader: dict, device: str, quantization: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    trust_remote_code = bool(require(loader, "trust_remote_code"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)

    model_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if quantization in ("4bit", "8bit"):
        if device != "cuda":
            raise SystemExit(f"quantization={quantization} requires CUDA but device={device}")
        from transformers import BitsAndBytesConfig

        if quantization == "4bit":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model_kwargs["quantization_config"] = bnb_cfg
        model_kwargs["device_map"] = require(loader, "device_map_cuda")
    elif quantization == "none":
        dtype_name = require(loader, "cuda_dtype") if device == "cuda" else require(loader, "cpu_dtype")
        # `dtype=` is the forward-compatible spelling; transformers 5.x accepts both.
        model_kwargs["dtype"] = getattr(torch, dtype_name)
        if device == "cuda":
            model_kwargs["device_map"] = require(loader, "device_map_cuda")
    else:
        raise SystemExit(f"unknown quantization {quantization!r} (expected none, 4bit or 8bit)")

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except Exception as exc:
        raise SystemExit(
            f"[decomposer] failed to load model {model_id}: {exc}\n"
            "Hint: a very new architecture may need a newer transformers release; if 4-bit "
            "loading is the problem, retry with --quantization 8bit or --quantization none."
        ) from exc

    if device != "cuda" and quantization == "none":
        model = model.to(device)
    model.eval()
    return tokenizer, model


#: peft's own record of the base model an adapter was trained on, written into the adapter
#: directory by ``save_pretrained``. Read by :func:`assert_adapter_base_model`.
ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_BASE_MODEL_FIELD = "base_model_name_or_path"


def assert_adapter_base_model(adapter_path: str | Path, *, model_id: str) -> dict[str, Any]:
    """Refuse an adapter trained on a different base model than the one loaded.

    LoRA weights attach by module name and shape, so an adapter trained on a
    same-architecture *different* base model (another Mistral-7B fine-tune, a different
    revision) attaches without error and silently produces numbers attributed to the wrong
    base. ``adapter_config.json`` records what it was trained on; this compares that against
    the run's ``model_id`` and fails hard, in the style of the ``src/model_size.py`` gate.

    Returns the record for the run's metrics; raises ``SystemExit`` on a mismatch, and also
    when the field is absent (an unverifiable adapter is not a silently accepted one).
    """
    path = Path(adapter_path)
    config_path = path / ADAPTER_CONFIG_FILE
    if not config_path.exists():
        raise SystemExit(
            f"[decomposer] REFUSING TO RUN: no {ADAPTER_CONFIG_FILE} in adapter {path}, so "
            f"the base model it was trained on cannot be checked against {model_id!r}. A "
            "peft adapter directory always carries that file; point --adapter at the "
            "directory train_lora.py wrote."
        )
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"[decomposer] {config_path} is not valid JSON: {exc}") from exc
    trained_on = payload.get(ADAPTER_BASE_MODEL_FIELD) if isinstance(payload, dict) else None
    if not trained_on:
        raise SystemExit(
            f"[decomposer] REFUSING TO RUN: {config_path} has no "
            f"{ADAPTER_BASE_MODEL_FIELD!r}, so the adapter's base model cannot be checked "
            f"against {model_id!r}. LoRA weights attach by module name and shape, so an "
            "adapter from a different base would load without complaint."
        )
    if str(trained_on) != str(model_id):
        raise SystemExit(
            f"[decomposer] REFUSING TO RUN: adapter base-model mismatch.\n"
            f"  adapter {path} was trained on: {trained_on}\n"
            f"  this run loads:                {model_id}\n"
            f"({config_path}, field {ADAPTER_BASE_MODEL_FIELD!r}.) LoRA weights attach by "
            "module name and shape, so the wrong base of the same architecture would attach "
            "silently and the run's numbers would be attributed to a model that never "
            "produced them. Run the adapter on its own base model, or point --adapter at the "
            "adapter trained on this one."
        )
    print(
        f"[decomposer] adapter base model OK: {trained_on} == run model_id "
        f"({config_path.name})"
    )
    return {
        "adapter_config_path": str(config_path),
        "adapter_base_model": str(trained_on),
        "run_model_id": str(model_id),
        "base_model_asserted": True,
    }


def attach_adapter(model, adapter_path: str | Path, *, model_id: str):
    """Attach a trained LoRA adapter (the fine-tuned arm of issue #13).

    Loaded on top of the same base model the prompting arm uses, so the two arms differ in
    the adapter and nothing else. That "same base model" is asserted, not assumed:
    :func:`assert_adapter_base_model` refuses before ``PeftModel.from_pretrained`` when the
    adapter names a different base. Returns ``(model, base_model_record)``.
    """
    path = Path(adapter_path)
    if not path.exists():
        raise SystemExit(f"[decomposer] adapter not found: {path}")
    base_model_record = assert_adapter_base_model(path, model_id=model_id)
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise SystemExit(
            "[decomposer] --adapter needs peft (in requirements.txt: peft==0.20.0). "
            f"Import failed: {exc}"
        ) from exc
    model = PeftModel.from_pretrained(model, str(path))
    model.eval()
    return model, base_model_record


#: The loud opt-out for running an adapter with few-shot examples anyway. Named so that it
#: cannot appear in a command line by accident, and so that it is visible in the run's
#: config snapshot.
ADAPTER_FEW_SHOT_OVERRIDE_FLAG = "--adapter-with-few-shot-i-know"


def check_adapter_few_shot_combination(
    *, adapter: str | None, no_few_shot: bool, override: bool
) -> dict[str, Any]:
    """Refuse ``--adapter`` without ``--no-few-shot`` (issue #13), unless overridden.

    Two things go wrong when few-shot examples are injected into an adapter's prompt. The
    adapter was fine-tuned on the zero-shot prompt (``train_lora.py`` renders the same
    template with the few-shot block empty), so it meets a prompt shape it never saw. And the
    examples come from the MuSiQue training pool the adapter was trained on - with
    ``--retrieval-input`` the candidates carry ``pool_few_shot_decomposition_musique`` from
    that pool - so the model can be shown its own training rows at inference.

    Returns a record for the run's config snapshot; raises ``SystemExit`` on the refused
    combination.
    """
    record = {
        "adapter": str(adapter) if adapter else None,
        "no_few_shot": bool(no_few_shot),
        "adapter_few_shot_override": bool(override),
    }
    if not adapter:
        return record
    if not no_few_shot and not override:
        raise SystemExit(
            "[decomposer] REFUSING TO RUN: --adapter without --no-few-shot.\n"
            "The adapter was fine-tuned on the zero-shot prompt (components/decomposer/"
            "train_lora.py builds it from this same template with the few-shot block empty), "
            "and the examples that would be injected come from the MuSiQue training pool the "
            "adapter trained on - so the run would both feed the model a prompt shape it "
            "never saw and risk showing it its own training rows.\n"
            "Pass --no-few-shot (this is the fine-tuned arm as specified), or "
            f"{ADAPTER_FEW_SHOT_OVERRIDE_FLAG} if you deliberately want few-shot on top of "
            "the adapter and will report the run as that, not as the fine-tuned arm."
        )
    if override and not no_few_shot:
        print(
            "WARNING: running --adapter WITH few-shot examples "
            f"({ADAPTER_FEW_SHOT_OVERRIDE_FLAG}). The prompt shape differs from the one the "
            "adapter was trained on, and the examples come from its own training pool: this "
            "run is not the fine-tuned arm of the comparison. It is recorded as "
            "adapter_few_shot_override: true in the config snapshot and the metrics."
        )
    return record


#: The loud opt-out for running an adapter on a prompt it was not trained on. Named the same
#: way as ADAPTER_FEW_SHOT_OVERRIDE_FLAG: it cannot be typed by accident, and it is recorded.
ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG = "--adapter-prompt-mismatch-i-know"

#: Written into the adapter directory by ``train_lora.py`` so a later evaluation run can
#: check prompt parity even when the training run directory is not around it.
ADAPTER_PROVENANCE_FILE = "training_provenance.json"

#: The training run's config snapshot, which sits next to the adapter directory
#: (``<run>/config.json``, ``<run>/adapter/``). This is what makes the guard work for
#: adapters trained before ADAPTER_PROVENANCE_FILE existed (exp-001).
TRAINING_SNAPSHOT_FILE = "config.json"
TRAINING_SCRIPT_NAME = "train_lora.py"

#: The prompt choices that must match between training and an adapter's evaluation run.
#: ``few_shot_examples_in_prompt`` is here as well as in
#: :func:`check_adapter_few_shot_combination` because the two guards answer different
#: questions: that one refuses a combination of flags, this one compares against what the
#: adapter actually saw.
ADAPTER_PROMPT_PARITY_FIELDS = (
    "guided",
    "prompt_file",
    "prompt_style",
    "few_shot_examples_in_prompt",
)

#: Content-level parity, compared **only when the training record carries it**. The four
#: fields above are the prompt *selection*; the sha256 of the rendered prompt file is the
#: prompt itself, which catches an edited prompt file that kept its name. ``train_lora.py``
#: records it from this training run onwards; the exp-001 snapshot predates it, and an absent
#: field is recorded as unchecked rather than refused (a re-train is not acceptable for it).
ADAPTER_PROMPT_PARITY_OPTIONAL_FIELDS = ("prompt_sha256",)


def _parity_value(value: Any) -> str:
    """Render a parity field for a human: ``null`` for a missing one, never ``'None'``.

    ``repr`` would print an absent field as the string ``'None'``, which reads like a prompt
    file literally named "None". A field the record does not carry is reported as ``null``.
    """
    if value is None:
        return "null (absent)"
    return repr(value)


def training_prompt_selection(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The prompt choices a training record states, as ``(selection, problems)``.

    Accepts both records ``train_lora.py`` writes, because they carry the same ``prompt``
    block: :data:`ADAPTER_PROVENANCE_FILE` inside the adapter directory, and the training
    run's config snapshot next to it. ``few_shot_examples_in_prompt`` is read directly when
    present and otherwise derived from the rendered ``few_shot_examples`` string (empty
    string = trained zero-shot), so an adapter trained before the provenance file existed is
    still checkable.
    """
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, dict):
        return {}, ["no 'prompt' block"]
    selection: dict[str, Any] = {}
    problems: list[str] = []
    for field in ADAPTER_PROMPT_PARITY_FIELDS:
        if field == "few_shot_examples_in_prompt":
            # A boolean when the record has one; otherwise derived from the rendered block,
            # which must at least be a string ("" = trained zero-shot).
            if field in prompt:
                if not isinstance(prompt[field], bool):
                    problems.append(
                        f"'prompt.{field}' is {prompt[field]!r} "
                        f"({type(prompt[field]).__name__}), not a boolean"
                    )
                else:
                    selection[field] = prompt[field]
            elif "few_shot_examples" in prompt:
                block = prompt["few_shot_examples"]
                if not isinstance(block, str):
                    problems.append(
                        f"'prompt.few_shot_examples' is {block!r} "
                        f"({type(block).__name__}), not a string"
                    )
                else:
                    selection[field] = bool(block.strip())
            else:
                problems.append(
                    "no 'prompt.few_shot_examples_in_prompt' or 'prompt.few_shot_examples'"
                )
            continue
        if field not in prompt:
            problems.append(f"no 'prompt.{field}'")
            continue
        value = prompt[field]
        # Strict types, no coercion: bool("false") is True and str(None) is "None", and
        # either would let a malformed record silently claim a training condition. A record
        # this guard cannot read exactly is not a record it should compare against.
        if field == "guided":
            if not isinstance(value, bool):
                problems.append(
                    f"'prompt.guided' is {value!r} ({type(value).__name__}), not a boolean"
                )
                continue
            selection[field] = value
            continue
        if not isinstance(value, str) or not value:
            problems.append(
                f"'prompt.{field}' is {value!r} ({type(value).__name__}), not a non-empty string"
            )
            continue
        selection[field] = value
    # Content-level parity, when the record carries it (see ADAPTER_PROMPT_PARITY_OPTIONAL_
    # FIELDS): compared only if present, so records written before it existed stay usable.
    for field in ADAPTER_PROMPT_PARITY_OPTIONAL_FIELDS:
        if field not in prompt:
            continue
        value = prompt[field]
        if not isinstance(value, str) or not value:
            problems.append(
                f"'prompt.{field}' is {value!r} ({type(value).__name__}), not a non-empty string"
            )
            continue
        selection[field] = value
    return selection, problems


def adapter_declared_base_model(adapter_path: str | Path) -> str | None:
    """``adapter_config.json``'s ``base_model_name_or_path``, or None when unreadable.

    The soft read of what :func:`assert_adapter_base_model` asserts: used to cross-check a
    training record against the adapter it sits beside, where an unreadable file is a "cannot
    cross-check" rather than a refusal (that refusal belongs at attach time, on a real run).
    """
    config_path = Path(adapter_path) / ADAPTER_CONFIG_FILE
    if not config_path.exists():
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get(ADAPTER_BASE_MODEL_FIELD)
    return str(value) if isinstance(value, str) and value else None


def read_adapter_training_record(adapter_path: str | Path) -> dict[str, Any]:
    """Find what an adapter was trained on: the provenance file, then the run snapshot.

    Looked at in this order, first usable one wins:

    1. ``<adapter>/training_provenance.json`` - written by ``train_lora.py`` next to the
       weights, so a copied adapter directory carries its own provenance;
    2. ``<adapter>/../config.json`` - the training run's config snapshot, for adapters trained
       before the provenance file existed (exp-001).

    A candidate is only *usable* if it says it came from ``train_lora.py`` (``script``) and its
    ``model_id`` agrees with the base model ``adapter_config.json`` names. Both checks apply to
    both candidates: the provenance file is a plain JSON file inside a directory anyone can
    copy, so "it is next to the weights" is not evidence that it describes them. A candidate
    that fails either check is recorded as a problem and the next one is tried; when the
    cross-check cannot be done at all (no readable ``adapter_config.json``, or a record with no
    ``model_id``) the record is still usable and says so.

    Returns a record for the run artifacts; never raises. The refusal is
    :func:`check_adapter_prompt_parity`'s, which needs the record either way.
    """
    path = Path(adapter_path)
    candidates = [
        ("adapter_provenance", path / ADAPTER_PROVENANCE_FILE),
        ("training_run_config", path.parent / TRAINING_SNAPSHOT_FILE),
    ]
    looked_at = [str(p) for _, p in candidates]
    declared_base_model = adapter_declared_base_model(path)
    problems: list[str] = []
    for source, candidate in candidates:
        if not candidate.exists():
            problems.append(f"{candidate}: not found")
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            problems.append(f"{candidate}: unreadable ({exc})")
            continue
        if not isinstance(payload, dict):
            problems.append(f"{candidate}: not a JSON object")
            continue
        script = payload.get("script")
        if script != TRAINING_SCRIPT_NAME:
            problems.append(
                f"{candidate}: 'script' is {script!r}, not {TRAINING_SCRIPT_NAME!r} (not a "
                f"record written by {TRAINING_SCRIPT_NAME})"
            )
            continue
        record_model_id = payload.get("model_id")
        cross_check: dict[str, Any] = {
            "checked": False,
            "record_model_id": record_model_id if isinstance(record_model_id, str) else None,
            "adapter_base_model": declared_base_model,
        }
        if isinstance(record_model_id, str) and record_model_id and declared_base_model:
            if record_model_id != declared_base_model:
                problems.append(
                    f"{candidate}: 'model_id' is {record_model_id!r} but "
                    f"{ADAPTER_CONFIG_FILE} names base model {declared_base_model!r} - this "
                    "record does not describe this adapter (a copied or stale file)"
                )
                continue
            cross_check["checked"] = True
        else:
            missing = (
                f"the record has no 'model_id'"
                if not (isinstance(record_model_id, str) and record_model_id)
                else f"no readable {ADAPTER_CONFIG_FILE}.{ADAPTER_BASE_MODEL_FIELD} beside it"
            )
            cross_check["note"] = (
                "unchecked: this record was not cross-checked against the adapter's own base "
                f"model because {missing}"
            )
        selection, field_problems = training_prompt_selection(payload)
        if field_problems:
            problems.append(f"{candidate}: " + "; ".join(field_problems))
            continue
        return {
            "found": True,
            "source": source,
            "path": str(candidate),
            "trained_on": selection,
            "training_run_id": payload.get("run_id"),
            "training_arm": payload.get("arm"),
            "model_id_cross_check": cross_check,
            "looked_at": looked_at,
            "problems": problems,
        }
    return {
        "found": False,
        "source": None,
        "path": None,
        "trained_on": None,
        "training_run_id": None,
        "training_arm": None,
        "model_id_cross_check": {
            "checked": False,
            "record_model_id": None,
            "adapter_base_model": declared_base_model,
            "note": "unchecked: no usable training record was found",
        },
        "looked_at": looked_at,
        "problems": problems,
    }


def check_adapter_prompt_parity(
    *,
    adapter: str | None,
    run_selection: dict[str, Any],
    override: bool,
) -> dict[str, Any]:
    """Refuse an adapter run whose prompt selection is not the one it was trained on.

    ``check_adapter_few_shot_combination`` covers one dimension of prompt parity (few-shot
    examples). It does not cover the others: ``--adapter --no-few-shot --guided`` was
    accepted, and it feeds the adapter a *guided* template with a hop line, while
    ``train_lora.py`` renders the unguided file (``prompt.guided`` false for exp-001). The
    hop line is exactly the difference the guided/unguided conditions exist to measure, so
    an adapter evaluated on the template it never saw produces a number that answers neither
    question.

    Ground truth is the training run's own record, not an assumption about what training
    does - see :func:`read_adapter_training_record`. No record found is also a refusal: an
    unverifiable adapter run is not a checked one.

    Returns a record for the config snapshot and the metrics; raises ``SystemExit`` on a
    mismatch (or an unreadable record) unless ``override``.
    """
    record: dict[str, Any] = {
        "checked": False,
        "override": bool(override),
        "run": dict(run_selection),
        "mismatches": [],
    }
    if not adapter:
        record["note"] = "no --adapter in this run, so there is no training prompt to match"
        return record

    found = read_adapter_training_record(adapter)
    record["training_record"] = {
        k: found[k]
        for k in ("found", "source", "path", "training_run_id", "training_arm",
                  "model_id_cross_check", "looked_at", "problems")
    }
    record["trained_on"] = found["trained_on"]

    if not found["found"]:
        detail = "\n  ".join(found["problems"]) or "no candidate paths"
        body = (
            f"cannot tell what adapter {adapter} was trained on, so its prompt cannot be "
            f"checked against this run's.\n"
            f"  {detail}\n"
            f"Expected {ADAPTER_PROVENANCE_FILE} in the adapter directory (written by "
            f"{TRAINING_SCRIPT_NAME}) or the training run's {TRAINING_SNAPSHOT_FILE} next to "
            f"it, naming {TRAINING_SCRIPT_NAME} in 'script' and this adapter's base model in "
            f"'model_id'."
        )
        if not override:
            raise SystemExit(
                f"[decomposer] REFUSING TO RUN: {body}\n"
                f"Point --adapter at the directory {TRAINING_SCRIPT_NAME} wrote, or pass "
                f"{ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} to run unchecked (recorded in the "
                "config snapshot and the metrics)."
            )
        record["note"] = (
            "unchecked: no training record found and "
            f"{ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} was passed, so this run's prompt is not "
            "known to be the one the adapter was trained on"
        )
        print(
            f"WARNING: running --adapter with its prompt UNCHECKED "
            f"({ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG}): {body}\n"
            "The run proceeds and is recorded as adapter_prompt_parity.checked false with "
            "that override; it is not the fine-tuned arm of the comparison unless the prompt "
            "is confirmed some other way."
        )
        return record

    trained_on = found["trained_on"]
    compared = list(ADAPTER_PROMPT_PARITY_FIELDS) + [
        field for field in ADAPTER_PROMPT_PARITY_OPTIONAL_FIELDS if field in trained_on
    ]
    skipped = [f for f in ADAPTER_PROMPT_PARITY_OPTIONAL_FIELDS if f not in trained_on]
    record["fields_compared"] = compared
    record["fields_not_in_training_record"] = skipped
    if skipped:
        record["note"] = (
            "unchecked (not a refusal): the training record carries no "
            + ", ".join(skipped)
            + f", so only {len(compared)} field(s) were compared. {TRAINING_SCRIPT_NAME} "
            "records it from 2026-08-19 onwards; records written before that (exp-001) "
            "predate it."
        )
    mismatches = [
        {"field": field, "trained_on": trained_on.get(field), "this_run": run_selection.get(field)}
        for field in compared
        if trained_on.get(field) != run_selection.get(field)
    ]
    record["mismatches"] = mismatches
    # "checked" means verified to match, the same way unguided_prompt_invariant uses it: an
    # overridden mismatch is a recorded mismatch, not a passed check.
    record["checked"] = not mismatches

    if mismatches:
        listing = "\n".join(
            f"  {m['field']}: trained on {_parity_value(m['trained_on'])}, this run "
            f"{_parity_value(m['this_run'])}"
            for m in mismatches
        )
        body = (
            "the adapter was fine-tuned on one prompt and this run renders another, so its "
            "numbers would not be the fine-tuned arm's.\n"
            f"{listing}\n"
            f"Training record: {found['path']} ({found['source']})."
        )
        if not override:
            raise SystemExit(
                f"[decomposer] REFUSING TO RUN: adapter prompt mismatch - {body}\n"
                "guided/prompt_file decide whether the prompt carries a hop line - the very "
                "difference the guided and unguided conditions exist to measure. Select the "
                "condition (or drop --guided) that renders the prompt the adapter was trained "
                f"on, or pass {ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} if you deliberately want "
                "the off-training prompt and will report the run as that, not as the "
                "fine-tuned arm."
            )
        record["note"] = (
            f"prompt mismatch accepted via {ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG}: this run is "
            "not the fine-tuned arm of the comparison"
        )
        print(
            f"WARNING: running --adapter on a MISMATCHED prompt "
            f"({ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG}): {body}\n"
            "The run proceeds and is recorded as adapter_prompt_parity.mismatches in the "
            "config snapshot and the metrics: it is not the fine-tuned arm of the comparison."
        )
        return record

    print(
        "[decomposer] adapter prompt parity OK: "
        + ", ".join(f"{field}={_parity_value(run_selection.get(field))}" for field in compared)
        + f" (training record: {found['path']})"
        + (f"; not in the record: {', '.join(skipped)}" if skipped else "")
    )
    return record


def adapter_note_lines(
    *,
    adapter: str | None,
    no_few_shot: bool,
    parity: dict[str, Any],
    base_model: dict[str, Any] | None,
    base_model_note: str | None,
) -> list[str]:
    """The run note's adapter bullets: which adapter, and what was actually checked.

    The two guards are refusals, so a run that reached the note either passed them or was
    overridden - and the note has to say which, in the same voice as the few-shot override
    line. A reader of ``notes.md`` should not have to open ``metrics.json`` to find out
    whether the fine-tuned arm was verified as such.
    """
    head = "- Adapter: " + (f"`{adapter}`" if adapter else "none (prompting arm)")
    if adapter and not no_few_shot:
        head += (
            f" - run WITH few-shot examples via {ADAPTER_FEW_SHOT_OVERRIDE_FLAG}: this is "
            "not the fine-tuned arm of the comparison."
        )
    if not adapter:
        return [head]

    if parity.get("checked"):
        compared = parity.get("fields_compared") or list(ADAPTER_PROMPT_PARITY_FIELDS)
        record = parity.get("training_record") or {}
        parity_line = (
            f"- Adapter prompt parity: checked OK on {len(compared)} field(s) "
            f"({', '.join(compared)}) against `{record.get('path')}` "
            f"({record.get('source')})"
        )
        skipped = parity.get("fields_not_in_training_record") or []
        if skipped:
            parity_line += (
                f"; not in that record, so not compared: {', '.join(skipped)}"
            )
    elif parity.get("mismatches"):
        listing = "; ".join(
            f"{m['field']} (trained on {_parity_value(m['trained_on'])}, this run "
            f"{_parity_value(m['this_run'])})"
            for m in parity["mismatches"]
        )
        parity_line = (
            f"- Adapter prompt parity: MISMATCHED and overridden via "
            f"{ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} - {listing}: this run is not the "
            "fine-tuned arm of the comparison."
        )
    else:
        parity_line = (
            f"- Adapter prompt parity: UNCHECKED and overridden via "
            f"{ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} - no usable training record beside the "
            "adapter, so the prompt is not known to be the one it was trained on: this run "
            "is not the fine-tuned arm of the comparison."
        )

    if base_model:
        base_line = (
            f"- Adapter base model: asserted - `{base_model['adapter_base_model']}` "
            f"({ADAPTER_CONFIG_FILE}) == run model_id `{base_model['run_model_id']}`"
        )
    else:
        base_line = "- Adapter base model: " + (
            base_model_note or "unasserted (no adapter was attached in this run)"
        )
    return [head, parity_line, base_line]


def generate(
    prompt_text: str,
    model,
    tokenizer,
    device: str,
    generation: dict,
    *,
    post_cfg: dict,
    max_step_lines: int | None = None,
) -> dict[str, Any]:
    """Generate one decomposition, with its cost and with how it ended.

    Cost (issue #13) is measured here rather than estimated later: ``prompt_tokens`` and
    ``completion_tokens`` are the tokenizer's own counts for this call, and
    ``latency_seconds`` is wall clock around ``model.generate`` only (tokenization and
    decoding excluded, so the number is comparable across arms).

    How it ended (issue #12) matters because a decomposition can be cut short two ways:

    - ``hit_max_new_tokens`` - the token budget ran out. In the arms with no step-line cap
      this is the only thing that bounds a runaway decomposition, so a truncated unguided
      output has to be distinguishable from a genuinely long one (otherwise the "unguided
      over-decomposes" reading and the "the token cap cut it off" reading are one number).
    - ``stopped_at_step_line_cap`` - the ``unguided_capped`` arm's ``StoppingCriteria``
      actually fired. It is read from the criterion's own state, not inferred from the step
      count: a model that ends on exactly the cap by itself is not a capped generation.

    Post-processing happens **before** the cap is trimmed, so a ``<think>`` preamble or a
    ``Question:`` echo cannot consume part of the step-line budget.
    """
    import torch

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_new_tokens = int(require(generation, "max_new_tokens"))
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    stopping_criteria = cap_state = None
    if max_step_lines:
        stopping_criteria, cap_state = make_step_line_stopping_criteria(
            tokenizer,
            prompt_len=prompt_tokens,
            max_step_lines=max_step_lines,
            post_cfg=post_cfg,
        )
    started = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=float(require(generation, "temperature")),
            top_p=float(require(generation, "top_p")),
            do_sample=bool(require(generation, "do_sample")),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=stopping_criteria,
        )
    if device == "cuda":
        # generate() is synchronous on the returned tensor, but sync explicitly so the
        # timing is the kernel time and not the launch time.
        torch.cuda.synchronize()
    latency_seconds = time.perf_counter() - started
    new_tokens = outputs[0][prompt_tokens:]
    completion_tokens = int(new_tokens.shape[0])
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    processed = post_process(raw, post_cfg)
    decomposition = trim_to_step_lines(processed, max_step_lines) if max_step_lines else processed
    return {
        # `text` is the raw generation, as the fine-tuning arm's caller expects.
        "text": raw.strip(),
        "decomposition": decomposition.strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_seconds": latency_seconds,
        "max_new_tokens": max_new_tokens,
        "hit_max_new_tokens": completion_tokens >= max_new_tokens,
        "step_lines": step_line_count(decomposition),
        "stopped_at_step_line_cap": bool(cap_state.fired) if cap_state else False,
    }


def cost_summary(results: list[dict]) -> dict[str, Any]:
    """Per-query token and latency cost over the rows that actually generated.

    Nothing is imputed: rows with no measurement (a dry run) are excluded, and when there
    are none every field is ``None`` with a note, because 0 tokens per query would be a
    false claim rather than a missing one.
    """
    measured = [r for r in results if r.get("latency_seconds") is not None]

    def mean(key: str) -> float | None:
        return statistics.fmean(float(r[key]) for r in measured) if measured else None

    def median(key: str) -> float | None:
        return statistics.median(float(r[key]) for r in measured) if measured else None

    summary: dict[str, Any] = {
        "rows_measured": len(measured),
        "rows_total": len(results),
        "mean_prompt_tokens_per_query": mean("prompt_tokens"),
        "median_prompt_tokens_per_query": median("prompt_tokens"),
        "mean_completion_tokens_per_query": mean("completion_tokens"),
        "median_completion_tokens_per_query": median("completion_tokens"),
        "mean_total_tokens_per_query": (
            statistics.fmean(
                float(r["prompt_tokens"]) + float(r["completion_tokens"]) for r in measured
            )
            if measured
            else None
        ),
        "mean_latency_seconds_per_query": mean("latency_seconds"),
        "median_latency_seconds_per_query": median("latency_seconds"),
        "total_generation_seconds": (
            sum(float(r["latency_seconds"]) for r in measured) if measured else None
        ),
        "definitions": {
            "prompt_tokens": "tokenizer token count of the rendered prompt for that row",
            "completion_tokens": "number of newly generated tokens for that row",
            "latency_seconds": (
                "wall clock around model.generate for that row (CUDA synchronized), "
                "excluding tokenization and decoding"
            ),
            "excluded_rows": "rows without a measurement (e.g. a --dry-run) are excluded",
        },
    }
    if not measured:
        summary["note"] = (
            "unmeasured: no row generated in this run (--dry-run), so tokens per query and "
            "latency per query are unknown, not zero"
        )
    return summary


# ------------------------------------------------------------------------ main


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Model folder under components/decomposer/models/")
    p.add_argument("--config", default="decomposer.json", help="Shared decomposer config")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--guided", action="store_true", default=None, help="Put the hop count in the prompt")
    p.add_argument(
        "--condition",
        default=None,
        help="Named condition from the config's 'conditions' block (e.g. unguided, "
        "oracle_guided, unguided_capped). Overrides the config's default 'condition'.",
    )
    p.add_argument(
        "--hop-predictions",
        default=None,
        help="Router predictions JSONL (one object per query, with the id and hop fields "
        "named by 'hop_predictions' in the config). Required by a condition whose "
        "hop_source is 'predictions' - the router-guided arm; refused by a 'gold' one.",
    )
    p.add_argument("--sample-size", type=int, default=None)
    p.add_argument("--embed-model", default=None, help="Key in decomposer.json embed_models")
    p.add_argument("--retrieval-input", default=None, help="Reranked/truncated top-k JSONL")
    p.add_argument("--retrieval-mode", default=None, help="Which <mode>_top_k list to use")
    p.add_argument("--retrieval-k", type=int, default=None)
    p.add_argument("--quantization", default=None, choices=["none", "4bit", "8bit"])
    p.add_argument(
        "--ordering",
        default=None,
        help="Order the k selected few-shot exemplars are shown in, overriding the config's "
        "'few_shot.ordering' the way --quantization overrides loader.quantization. "
        f"{list(FEW_SHOT_ORDERINGS)}: 'as_is' is retrieval-rank order (highest similarity "
        "first, the behaviour of every run up to exp-015), 'reversed' is the same k "
        "exemplars lowest similarity first, 'shuffled' is a seeded per-question permutation "
        f"of them (needs --ordering-seed; issue #60). {sorted(FEW_SHOT_ORDERINGS_RESERVED)} "
        "is a reserved name and is refused - see ADR 0032 item 5. Selection is unaffected: "
        "every ordering shows the same k exemplars.",
    )
    p.add_argument(
        "--ordering-seed",
        type=int,
        default=None,
        help="Required with --ordering shuffled and refused with every other ordering (issue "
        "#60, ADR 0039 item 5). Seeds each question's exemplar permutation from (this seed, "
        "query id); the decoding seed (--seed) is untouched.",
    )
    p.add_argument(
        "--adapter",
        default=None,
        help="Trained LoRA adapter directory (the fine-tuned arm; see train_lora.py).",
    )
    p.add_argument(
        "--no-few-shot",
        action="store_true",
        help="Leave the prompt's few-shot block empty. Required with --adapter, which was "
        "trained on the zero-shot prompt: injecting examples at inference would feed it a "
        "prompt shape it never saw, from the pool it trained on.",
    )
    p.add_argument(
        ADAPTER_FEW_SHOT_OVERRIDE_FLAG,
        action="store_true",
        help="Deliberately run --adapter WITH few-shot examples. Refused by default (see "
        "check_adapter_few_shot_combination); such a run is not the fine-tuned arm of the "
        "comparison and is recorded as an override. NOTE: few-shot examples are also a "
        "prompt difference from the zero-shot prompt the adapter was trained on, so the "
        f"prompt-parity guard refuses too - this flag alone is not enough, and "
        f"{ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG} has to be passed with it.",
    )
    p.add_argument(
        ADAPTER_PROMPT_PARITY_OVERRIDE_FLAG,
        action="store_true",
        help="Deliberately run --adapter on a prompt it was not trained on (a different "
        "guided setting, prompt file, prompt style, prompt content or few-shot setting), or "
        "with no usable training record to check against. Refused by default (see "
        "check_adapter_prompt_parity); such a run is not the fine-tuned arm of the "
        "comparison and is recorded as an override. This is also the second flag needed "
        f"alongside {ADAPTER_FEW_SHOT_OVERRIDE_FLAG}.",
    )
    p.add_argument(
        "--weight-edit",
        default=None,
        help="Edit spec JSON (exp-038 / ADR 0042, components/decomposer/weight_space_repair.py). "
        "Needs --quantization none. After the model and any --adapter are loaded, the adapter "
        "is merged and the spec's edit is applied in place before generation. The config "
        "snapshot records the spec path; the metrics record the validated spec, the spec "
        "FILE's sha256, the direction file's sha256 (direction edits) and the per-tensor "
        "change. Omitted (the default): no weight_edit key is written anywhere and nothing "
        "else changes.",
    )
    p.add_argument("--output-root", default=None)
    p.add_argument(
        "--resume",
        default=None,
        help="Continue an interrupted run in this run directory (one that has "
        f"{RESUME_KEY_FILE} and {PARTIAL_RESULTS_FILE} but no results.json). Refused unless "
        "this invocation's resume key (git commit, effective prompt template, seed, retrieval "
        "sha256, model, condition, decoding, query ids, ...) equals the recorded one. Rows "
        "already in the partial file are kept as they are and not generated again; "
        "results.json and metrics.json are built from all rows. Not combinable with "
        "--output-root.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Assemble prompts and write artifacts without loading a model or generating.",
    )
    p.add_argument("--dry-run-limit", type=int, default=5)
    p.add_argument(
        "--allow-unpinned-eval-set",
        action="store_true",
        help="Permit a run whose loaded row counts do not match the config's "
        "'eval_rows_per_hop' (the pinned ADR 0007 set). For fixture and smoke runs only: "
        "the metrics JSON then records evaluation_set.pinned=false, and such a run is not an "
        "experiment arm. With --eval-set it downgrades the named-set assertion the same way.",
    )
    p.add_argument(
        "--eval-set",
        default=None,
        help="Run on a NAMED non-pinned evaluation set from configs/eval_sets.json (e.g. "
        "musique_dev_full, issue #56) instead of the ADR 0007 pinned 600. The loaded ids are "
        "then asserted against that set's source file by id (src/eval_sets.py) in place of the "
        "pinned-set assertion. Omitted (the default): the pinned-set assertion runs exactly as "
        "before.",
    )
    return p.parse_args()


#: Written into every run directory before the first row is generated; ``--resume`` compares
#: it field by field with the resuming invocation's own key and refuses on any difference.
RESUME_KEY_FILE = "resume_key.json"
#: One JSON object per finished row, appended (flush + fsync) as each row completes, so a run
#: that dies mid-decode keeps every row it finished.
PARTIAL_RESULTS_FILE = "results.partial.jsonl"


def resume_key(**fields: Any) -> dict[str, Any]:
    """The identity a resumed run must share with the run it continues.

    Everything that decides what a row's output is: code (git commit + the dirty file list),
    the effective prompt template, seed, model, condition, quantization, few-shot ordering,
    retrieval input and hop predictions (by sha256), decoding, the step parser, and the exact
    ordered list of query ids. Values are JSON-normalised so a key read back from disk compares
    equal to a freshly built one.
    """
    return json.loads(json.dumps(fields, sort_keys=True, default=str))


def load_partial_results(output_dir: Path, *, expected_ids: Sequence[str]) -> dict[str, dict]:
    """Rows already finished in ``output_dir`` (from ``results.partial.jsonl``), by query id.

    A truncated LAST line (the process died while writing it) is dropped and the file is
    rewritten without it; that row is simply generated again. Any other unreadable line, a
    duplicate query id, or a query id that is not in this run's rows is a refusal.
    """
    path = output_dir / PARTIAL_RESULTS_FILE
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n == len(lines) - 1:
                print(f"[decomposer] --resume: dropping a truncated last line of {path}")
                path.write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8",
                )
                break
            raise SystemExit(f"--resume: line {n + 1} of {path} is not valid JSON")
    wanted = set(expected_ids)
    out: dict[str, dict] = {}
    for r in rows:
        qid = str(r.get("query_id"))
        if qid in out:
            raise SystemExit(f"--resume: query id {qid!r} appears twice in {path}")
        if qid not in wanted:
            raise SystemExit(f"--resume: query id {qid!r} in {path} is not among this run's rows")
        out[qid] = r
    return out


def append_partial_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def sha256_file(path: Path) -> str:
    """Content address of a consumed input, so an artifact says which bytes it read."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_retrieval_input(
    cli_value: str | None, cfg: dict, paths_cfg: dict
) -> str | None:
    """The retrieval input, refusing the silent-fallback path when the config forbids it.

    Resolution order, first non-empty wins:

    1. ``--retrieval-input`` (a path, absolute or repo-relative) - fixture and smoke runs;
    2. ``retrieval.input`` - an explicit path in the config;
    3. ``retrieval.input_key`` - a ``datasets.<key>`` in the paths config, resolved against
       ``data_root``. This is the repo's convention for a path to data outside the tree
       (``questions_template_key``, ``few_shot_pool_key``, ...), and it is how ADR 0014
       pins the MuSiQue conditions to the v1 artifact without an absolute path in a config.

    ``retrieval.input`` and ``retrieval.input_key`` may not both be set: two paths in one
    config, one of them silently ignored, is exactly the kind of difference that would make
    two arms incomparable without saying so.

    ``configs/decomposer_musique.json`` sets ``retrieval.require_input``: the few-shot
    method is fixed by ADR 0006 (bi-encoder top-20 -> cross-encoder top-5, typed masking)
    and is an upstream artifact this runner cannot rebuild. With no retrieval input, a
    few-shot-enabled model folder falls back to the committed **MetaQA** exemplar pool via
    a seeded random draw - a different method, run under the label of the fixed one. For
    the MuSiQue conditions that is a refusal, not a default.
    """
    explicit = require(cfg, "retrieval.input")
    input_key = optional(cfg, "retrieval.input_key")
    src = cfg.get("_config_path", "<config>")
    if explicit and input_key:
        raise SystemExit(
            f"{src} sets both 'retrieval.input' ({explicit!r}) and 'retrieval.input_key' "
            f"({input_key!r}); set exactly one, so the config names one retrieval file."
        )
    value = cli_value or explicit
    # Resolved only when nothing more specific was given, so a fixture run under a paths
    # config that does not carry the key still works off --retrieval-input.
    if not value and input_key:
        value = str(data_path(paths_cfg, input_key))
    if value:
        return value
    if not optional(cfg, "retrieval.require_input"):
        return None
    raise SystemExit(
        f"no retrieval input: pass --retrieval-input, or set 'retrieval.input' / "
        f"'retrieval.input_key' in {src}.\n"
        f"{src} sets 'retrieval.require_input', because the few-shot method for this config "
        "is fixed by ADR 0006 (bi-encoder top-20 -> cross-encoder top-5 rerank, typed "
        "masking) and lives in an upstream artifact. Without it the run would "
        "silently fall back to random exemplars from the committed MetaQA pool, which is "
        "neither that method nor a MuSiQue pool - and every condition would be scored under "
        "a method the config does not describe."
    )


def _sample(ids: list[str], limit: int = 10) -> str:
    shown = ", ".join(ids[:limit])
    return shown + (f" ... (+{len(ids) - limit} more)" if len(ids) > limit else "")


def load_pinned_eval_ids(
    paths_cfg: dict, cfg: dict, hops: list[int], data_root: Path
) -> tuple[set[str], list[str], list[str]]:
    """The id set of the pinned ADR 0007 evaluation files: ``(ids, files, problems)``.

    Read from ``datasets.<questions_template_key>``, i.e. exactly the three files ADR 0007
    names. Problems (a missing file, a duplicate id) are returned rather than raised, so
    ``--allow-unpinned-eval-set`` can downgrade them to a warning for a fixture run.
    """
    template = require(paths_cfg, "datasets." + require(cfg, "questions_template_key"))
    question_field = require(cfg, "questions_jsonl.question_field")
    id_field = require(cfg, "questions_jsonl.id_field")
    ids: set[str] = set()
    files: list[str] = []
    problems: list[str] = []
    for hop in hops:
        path = resolve_path(template.format(hop=hop), data_root)
        files.append(str(path))
        if not path.exists():
            problems.append(f"pinned evaluation file for hop {hop} not found: {path}")
            continue
        for item in load_question_items(
            path,
            questions_format=require(cfg, "questions_format"),
            question_field=question_field,
            id_field=id_field,
        ):
            qid = str(item["query_id"])
            if qid in ids:
                problems.append(f"duplicate id across the pinned files: {qid}")
            ids.add(qid)
    return ids, files, problems


def assert_pinned_eval_set(
    rows_per_hop: dict[str, int],
    total: int,
    *,
    cfg: dict,
    hops: list[int],
    allow_unpinned: bool,
    source: str,
    loaded_ids: set[str] | None = None,
    pinned_ids: set[str] | None = None,
    pinned_files: list[str] | None = None,
    pinned_id_problems: list[str] | None = None,
    remedy: str | None = None,
    component: str = "decomposer",
) -> dict[str, Any]:
    """Assert the run loaded the pinned evaluation set - by **id**, not only by count.

    ADR 0007 pins the MuSiQue evaluation set to 600 questions, 200 per hop depth, and ADR
    0011's house stance is that a comparison across different sets is not a comparison. Two
    things are checked, and both refuse:

    - the per-hop row counts match ``eval_rows_per_hop``;
    - the loaded question ids are **exactly** the ids in the three files ADR 0007 names.
      Counts alone let a different 600 questions through, and 600 rows of the wrong questions
      is not the pinned set - so the ids are compared, and a mismatch names the offenders.

    ``--allow-unpinned-eval-set`` is the explicit, recorded opt-out for fixture runs.

    ``remedy`` is the caller-specific sentence the refusal ends with, and ``component`` is
    the tag the allowed-by-flag warning prints under. Both exist because this assertion is
    shared: the decomposer's remedy is to point ``--retrieval-input`` at a file built over
    the pinned questions, while the answering backend's
    (``components/answerer/run_answerer.py``) is to point ``--predictions`` at a run over
    them. A wrong remedy in an otherwise correct refusal sends the reader to the wrong flag,
    and a warning tagged ``[decomposer]`` during an answering run sends them to the wrong
    script (PR #32 review, N-3).
    """
    expected_per_hop = optional(cfg, "eval_rows_per_hop")
    record: dict[str, Any] = {
        "expected_rows_per_hop": expected_per_hop,
        "expected_hops": hops,
        "rows_source": source,
        "pinned": None,
        "allow_unpinned_flag": allow_unpinned,
        "id_identity_checked": False,
        "pinned_id_files": pinned_files,
        "pinned_id_count": len(pinned_ids) if pinned_ids is not None else None,
    }
    if expected_per_hop is None:
        record["note"] = (
            "this config declares no 'eval_rows_per_hop', so no pinned-set assertion applies"
        )
        return record

    expected_per_hop = int(expected_per_hop)
    expected_total = expected_per_hop * len(hops)
    problems: list[str] = list(pinned_id_problems or [])
    for hop in hops:
        got = int(rows_per_hop.get(str(hop), 0))
        if got != expected_per_hop:
            problems.append(f"hop {hop}: loaded {got}, expected {expected_per_hop}")
    unexpected = sorted(set(rows_per_hop) - {str(h) for h in hops})
    if unexpected:
        problems.append(
            "rows at hop depths the config does not list: "
            + ", ".join(f"{h} ({rows_per_hop[h]} rows)" for h in unexpected)
        )
    if total != expected_total:
        problems.append(f"total: loaded {total}, expected {expected_total}")

    # Identity, not just arithmetic: a decoy 600 has the right counts and the wrong questions.
    if pinned_ids and loaded_ids is not None:
        record["id_identity_checked"] = True
        missing = sorted(pinned_ids - loaded_ids)
        extra = sorted(loaded_ids - pinned_ids)
        record["ids_missing_count"] = len(missing)
        record["ids_unexpected_count"] = len(extra)
        if missing:
            problems.append(
                f"{len(missing)} pinned id(s) were not loaded: {_sample(missing)}"
            )
        if extra:
            problems.append(
                f"{len(extra)} loaded id(s) are not in the pinned files: {_sample(extra)}"
            )
    elif not pinned_ids:
        problems.append(
            "the pinned evaluation files yielded no ids, so identity could not be checked"
        )

    record["pinned"] = not problems
    if not problems:
        return record

    detail = "\n".join(f"  - {p}" for p in problems)
    if allow_unpinned:
        record["note"] = (
            "the rows loaded are not the config's pinned evaluation set (counts and/or ids); "
            "permitted by --allow-unpinned-eval-set. This run is not an experiment arm.\n"
            + detail
        )
        print(
            f"[{component}] WARNING: not the pinned evaluation set (allowed by "
            f"--allow-unpinned-eval-set):\n{detail}"
        )
        return record
    src = cfg.get("_config_path", "<config>")
    raise SystemExit(
        f"the rows loaded are not the pinned evaluation set declared in {src} "
        f"(eval_rows_per_hop={expected_per_hop} for hops {hops}, {expected_total} total, and "
        "the question ids of the three ADR 0007 files).\n"
        f"{detail}\n"
        f"Loaded per hop: {rows_per_hop} (total {total}), source: {source}.\n"
        f"Pinned id files: {pinned_files}\n"
        "ADR 0007 pins that set and ADR 0011's stance is that a comparison across different "
        "evaluation sets is not a comparison, so this is a refusal. "
        + (
            remedy
            or "Point --retrieval-input at a file built over exactly those questions, or "
            "pass --allow-unpinned-eval-set for a fixture run that is not an experiment arm."
        )
    )


def main() -> None:
    args = _parse_args()

    # Before anything is loaded: an adapter run with few-shot examples is refused here, so a
    # multi-hour evaluation cannot produce a run that is not the arm it claims to be.
    adapter_record = check_adapter_few_shot_combination(
        adapter=args.adapter,
        no_few_shot=bool(args.no_few_shot),
        override=bool(args.adapter_with_few_shot_i_know),
    )

    cfg = load_config(args.config)
    paths_cfg = load_paths(require(cfg, "paths_config"))
    limits = load_limits(require(cfg, "model_limits_config"))

    models_root = resolve_path(require(paths_cfg, "repo.decomposer_models_dir"), _REPO_ROOT)
    model_dir = models_root / args.model
    if not model_dir.is_dir():
        raise SystemExit(f"model folder not found: {model_dir}")
    model_cfg = load_config(model_dir / "config.json")

    condition_name, condition = resolve_condition(cfg, args.condition)

    seed = args.seed if args.seed is not None else int(require(cfg, "seed"))
    guided = resolve_guided(args.guided, condition_name, condition, cfg)
    stop_after_step_lines = resolve_step_line_cap(condition_name, condition)
    count_first = resolve_count_first(
        condition_name, condition, guided=guided, stop_after_step_lines=stop_after_step_lines
    )
    if count_first and args.adapter:
        raise SystemExit(
            "count_first is refused with --adapter: the adapter was trained on a prompt and "
            "a target without the '[N hops]' line."
        )
    hop_source_record = resolve_hop_source(
        condition_name,
        condition,
        cfg,
        guided=guided,
        cli_predictions=args.hop_predictions,
    )
    sample_size = args.sample_size if args.sample_size is not None else require(cfg, "sample_size")
    embed_key = args.embed_model or require(cfg, "embed_model")
    embed_model_id = require(cfg, f"embed_models.{embed_key}")
    retrieval_input = resolve_retrieval_input(args.retrieval_input, cfg, paths_cfg)
    retrieval_mode = args.retrieval_mode or require(cfg, "retrieval.mode")
    retrieval_k = args.retrieval_k if args.retrieval_k is not None else int(require(cfg, "retrieval.k"))
    retrieval_modes = require(cfg, "retrieval.modes")
    if retrieval_mode not in retrieval_modes:
        raise SystemExit(f"retrieval mode {retrieval_mode!r} not in {retrieval_modes}")
    quantization = args.quantization or require(model_cfg, "loader.quantization")
    if args.weight_edit and quantization != "none":
        raise SystemExit(
            f"[decomposer] REFUSING: --weight-edit needs unquantized weights (quantization "
            f"'none'), got {quantization!r}. An edit written into 4-/8-bit weights is not the "
            "edit the spec describes (ADR 0042)."
        )
    # Required in both shared configs rather than defaulted here, for the same reason
    # few_shot_exemplar_hop_count is: the order exemplars are shown in is a design decision
    # (supervisor assignment A5), and a run must not be able to get one by omission.
    few_shot_ordering = resolve_few_shot_ordering(
        args.ordering if args.ordering is not None else require(cfg, "few_shot.ordering"),
        src=(
            "--ordering"
            if args.ordering is not None
            else f"few_shot.ordering in {cfg.get('_config_path', '<config>')}"
        ),
    )
    few_shot_ordering_source = "--ordering" if args.ordering is not None else "config"
    # Refused before any work: a shuffled run with no seed, or a seed on a run it would not
    # affect (issue #60). Only the CLI carries a seed, so the source is --ordering-seed.
    few_shot_ordering_seed = check_ordering_seed(
        few_shot_ordering, args.ordering_seed, src="--ordering-seed"
    )
    hops = [int(h) for h in require(cfg, "hops")]
    unguided_hop_placeholder = require(cfg, "unguided_hop_placeholder")
    # Required in every config rather than defaulted here: what an exemplar's hop line says is
    # a design decision (Jahid, 2026-08-19), and the two configs answer it differently.
    exemplar_hop_mode = require(cfg, "few_shot_exemplar_hop_count")
    if exemplar_hop_mode not in EXEMPLAR_HOP_MODES:
        raise SystemExit(
            f"few_shot_exemplar_hop_count in {cfg.get('_config_path', '<config>')} is "
            f"{exemplar_hop_mode!r}; expected one of {list(EXEMPLAR_HOP_MODES)}"
        )

    prompt_style = require(model_cfg, "prompt_style")
    generation_overrides = optional(cfg, "generation_overrides")
    generation = apply_generation_overrides(
        dict(require(model_cfg, "generation")),
        generation_overrides,
        cfg.get("_config_path", "<config>"),
    )
    loader = dict(require(model_cfg, "loader"))
    few_shot_cfg = dict(require(model_cfg, "few_shot"))
    model_post_cfg = dict(require(model_cfg, "post_process"))
    # Issue #60 / ADR 0039 item 4 (H3): the decomposer's scaffold labels get the model
    # folder's 'Question:' semantics (truncate at the first occurrence). Required in both
    # shared configs rather than defaulted, like few_shot.ordering: what counts as a step is
    # a scoring decision and must not be acquired by omission.
    scaffold_truncate_at = require(cfg, "step_parser.scaffold_truncate_at")
    try:
        post_cfg = with_scaffold_truncate_markers(model_post_cfg, scaffold_truncate_at)
    except ValueError as exc:
        raise SystemExit(
            f"step_parser.scaffold_truncate_at in {cfg.get('_config_path', '<config>')}: {exc}"
        ) from exc
    prompt_log_every = int(require(model_cfg, "logging.prompt_log_every"))
    # Which items get a prompt logged BY ID, on top of the every-Nth positional sample
    # (ADR 0033, supervisor item A4). Required in the shared config rather than defaulted
    # here, for the same reason as few_shot.ordering: a run must not acquire an inspection
    # set by omission. null disables it - that is what the MetaQA config sets, since the 45
    # are MuSiQue ids and its questions carry no ids at all.
    try:
        anchor_ids, anchor_ids_path = load_anchor_ids_for_logging(
            require(cfg, "logging.anchor_ids_file"), _REPO_ROOT
        )
    except AnchorSetError as exc:
        raise SystemExit(
            f"[decomposer] logging.anchor_ids_file in "
            f"{cfg.get('_config_path', '<config>')}: {exc}"
        ) from exc

    device = "cpu"
    if not args.dry_run:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    current_run_id = run_id()
    seeded = set_global_seed(seed)

    output_root = (
        Path(args.output_root)
        if args.output_root is not None
        else runs_path(paths_cfg, require(cfg, "output_subdir"), args.model)
    )
    output_dir = output_root / current_run_id
    if args.resume is not None:
        if args.output_root is not None:
            raise SystemExit("--resume and --output-root are exclusive: the run dir is given")
        output_dir = Path(args.resume)
        output_root = output_dir.parent
        if not (output_dir / RESUME_KEY_FILE).exists():
            raise SystemExit(f"--resume: {output_dir / RESUME_KEY_FILE} not found")
        if (output_dir / "results.json").exists():
            raise SystemExit(f"--resume: {output_dir} already has results.json (run complete)")

    # Prompt file: the unguided variant when one exists and the run is unguided.
    unguided_prompt_file = require(model_cfg, "unguided_prompt_file")
    prompt_file = require(model_cfg, "prompt_file")
    if not guided and unguided_prompt_file:
        prompt_file = unguided_prompt_file
    # exp-045 (ADR 0051): an optional shared-config prompt variant. Absent - every config before
    # exp-045 - nothing below changes; present, its prompt file replaces the folder's unguided one.
    prompt_variant = load_prompt_variant(
        optional(cfg, "prompt_variant"), src=cfg.get("_config_path", "<config>")
    )
    if prompt_variant is not None:
        if guided:
            raise SystemExit(
                f"prompt_variant {prompt_variant['name']!r} is for unguided runs only; this run is guided"
            )
        prompt_file = prompt_variant["unguided_prompt_file"]
    prompt_path = model_dir / prompt_file
    if not prompt_path.exists():
        raise SystemExit(f"prompt file not found: {prompt_path}")
    # Universal-newline read, as v1 did: the rendered prompt is unchanged by this fix even
    # for a CRLF prompt file. The invariant below reads the raw bytes instead, so a line
    # ending is part of what it compares.
    prompt_template = prompt_path.read_text(encoding="utf-8")
    config_src = cfg.get("_config_path", "<config>")
    prompt_invariant: dict[str, Any] = {
        "checked": False,
        "note": (
            f"{config_src} does not set 'unguided_prompt_must_equal_guided_minus_hop_lines', "
            "so the unguided/guided prompt relationship is unchecked for this run"
        ),
    }
    if not guided and optional(cfg, "unguided_prompt_must_omit_hop_count"):
        assert_unguided_prompt_omits_hop_count(
            prompt_template,
            prompt_path=prompt_path,
            model=args.model,
            config_src=config_src,
        )
    if optional(cfg, "unguided_prompt_must_equal_guided_minus_hop_lines"):
        guided_path = model_dir / require(model_cfg, "prompt_file")
        if not unguided_prompt_file:
            raise SystemExit(
                f"{config_src} sets 'unguided_prompt_must_equal_guided_minus_hop_lines', but "
                f"model folder {args.model!r} has no 'unguided_prompt_file' to check against "
                f"{guided_path}. The unguided arms cannot run on this folder."
            )
        unguided_path = model_dir / unguided_prompt_file
        if not unguided_path.exists():
            raise SystemExit(f"unguided prompt file not found: {unguided_path}")
        prompt_invariant = assert_unguided_is_guided_minus_hop_lines(
            guided_template=guided_path.read_bytes().decode("utf-8"),
            unguided_template=unguided_path.read_bytes().decode("utf-8"),
            guided_path=guided_path,
            unguided_path=unguided_path,
            model=args.model,
            config_src=config_src,
        )
        print(
            "[decomposer] prompt invariant OK: "
            f"{unguided_path.name} == {guided_path.name} minus "
            f"{len(prompt_invariant['hop_lines_removed'])} hop-bearing line(s)"
        )

    # Whether this run's prompt will actually carry few-shot examples. Computed here, before
    # the adapter prompt-parity guard, because that guard compares it against what the
    # adapter was trained on; the few-shot machinery below reads the same value.
    few_shot_enabled = (
        bool(require(few_shot_cfg, "enabled"))
        and "{few_shot_examples}" in prompt_template
        and not args.no_few_shot
    )

    # Count-first (exp-037): one rule line added to the unguided template, after the prompt
    # guards above ran on the unmodified file. The file's own sha256 stays prompt_sha256;
    # the effective template is hashed separately so the arm's prompt is checkable.
    count_first_record: dict[str, Any] | None = None
    if count_first:
        if not few_shot_enabled:
            raise SystemExit(
                f"condition {condition_name!r}: count_first needs a few-shot block - the "
                "'[N hops]' format is demonstrated by the exemplars, and this run has none "
                "(few_shot.enabled false, no {few_shot_examples} slot, or --no-few-shot)."
            )
        try:
            prompt_template = insert_instruction_line(
                prompt_template,
                instruction=count_first["instruction"],
                insert_after=count_first["insert_after"],
            )
        except ValueError as exc:
            raise SystemExit(
                f"condition {condition_name!r}: count_first cannot be applied to "
                f"{prompt_path}: {exc}"
            ) from exc
        count_first_record = {
            **count_first,
            "count_line_format": "[{n} hops]",
            "exemplar_count": "each exemplar's own gold step count (exemplar_gold_hop_count)",
            "effective_template_sha256": hashlib.sha256(
                prompt_template.encode("utf-8")
            ).hexdigest(),
        }

    # Computed once here rather than inline in the snapshot: the adapter prompt-parity guard
    # below compares it against the training record's own prompt_sha256 when that record
    # carries one, so both must be the same number.
    prompt_sha256 = sha256_file(prompt_path)

    # Still before the model is loaded: an adapter evaluated on a prompt it never saw during
    # training is refused here, next to the prompt selection it is checked against.
    adapter_prompt_parity = check_adapter_prompt_parity(
        adapter=args.adapter,
        run_selection={
            "guided": bool(guided),
            "prompt_file": prompt_file,
            "prompt_style": prompt_style,
            "few_shot_examples_in_prompt": bool(few_shot_enabled),
            "prompt_sha256": prompt_sha256,
        },
        override=bool(args.adapter_prompt_mismatch_i_know),
    )

    chat_marker = None
    if prompt_style == "chat_template":
        chat_marker = require(model_cfg, "chat_template.split_marker")
        split_chat_template(prompt_template, chat_marker)  # fail fast on a bad prompt
    elif prompt_style != "plain":
        raise SystemExit(f"unknown prompt_style {prompt_style!r} (expected plain or chat_template)")

    # Content-address the retrieval input: the three arms are comparable only if they read
    # the same few-shot exemplars, and "same path" does not prove "same bytes" for a file
    # that lives outside git (ADR 0011 - a comparison claim needs the artifacts to be
    # verifiable from what is committed).
    retrieval_path: Path | None = None
    retrieval_sha256: str | None = None
    if retrieval_input:
        retrieval_path = Path(retrieval_input)
        if not retrieval_path.is_absolute():
            retrieval_path = _REPO_ROOT / retrieval_path
        if not retrieval_path.exists():
            raise SystemExit(f"retrieval input not found: {retrieval_path}")
        retrieval_sha256 = sha256_file(retrieval_path)

    # The router's predictions, content-addressed for the same reason as the retrieval input:
    # a with-router arm is only comparable to a without-router one if the routing decisions
    # it actually used can be identified from the run record.
    hop_predictions_path: Path | None = None
    if hop_source_record["source"] == "predictions":
        hop_predictions_path = Path(hop_source_record["predictions_file"])
        if not hop_predictions_path.is_absolute():
            hop_predictions_path = _REPO_ROOT / hop_predictions_path
        if not hop_predictions_path.exists():
            raise SystemExit(
                f"hop predictions file not found: {hop_predictions_path}\n"
                "Point --hop-predictions at a router run's predictions JSONL "
                "(components/router/run_router.py writes one per run when its question "
                "source carries ids)."
            )
        hop_source_record["predictions_file_resolved"] = str(hop_predictions_path)
        hop_source_record["predictions_file_sha256"] = sha256_file(hop_predictions_path)

    snapshot = {
        "script": Path(__file__).name,
        "created_utc": now_iso(),
        "run_id": current_run_id,
        "component": "decomposer",
        "model": args.model,
        "model_id": require(model_cfg, "model_id"),
        "model_name": require(model_cfg, "model_name"),
        "prompt_style": prompt_style,
        "prompt_file": prompt_file,
        "prompt_path": str(prompt_path),
        "prompt_sha256": prompt_sha256,
        "unguided_prompt_invariant": prompt_invariant,
        "condition": condition_name,
        "condition_settings": condition,
        "guided": guided,
        "hop_source": hop_source_record,
        "stop_after_step_lines": stop_after_step_lines,
        # Only on a count-first arm, so every other arm's snapshot keeps its schema.
        **({"count_first": count_first_record} if count_first_record else {}),
        # Only with a prompt variant (exp-045), for the same reason.
        **({"prompt_variant": prompt_variant} if prompt_variant else {}),
        "seed": seed,
        "seeded": seeded,
        "sample_size": sample_size,
        "hops": hops,
        "few_shot_exemplar_hop_count": exemplar_hop_mode,
        # The resolved ordering, after --ordering has had its say, so a run's exemplar order
        # is checkable from the committed artifacts rather than from the command line.
        "few_shot_ordering": few_shot_ordering,
        "few_shot_ordering_source": few_shot_ordering_source,
        "few_shot_ordering_seed": few_shot_ordering_seed,
        "questions_template_key": require(cfg, "questions_template_key"),
        "questions_format": require(cfg, "questions_format"),
        "device": device,
        "quantization": quantization,
        **adapter_record,
        "adapter_prompt_parity": adapter_prompt_parity,
        "embed_model": embed_key,
        "embed_model_id": embed_model_id,
        "retrieval": {
            # The config's own literal value, null included: this slot says what the
            # committed config sets, and the path this run actually read is
            # 'input_resolved' (plus its sha256). Recording the resolved absolute path here
            # made the snapshot disagree with the config it names.
            "input": require(cfg, "retrieval.input"),
            "input_key": optional(cfg, "retrieval.input_key"),
            "input_resolved": str(retrieval_path) if retrieval_path else None,
            "input_sha256": retrieval_sha256,
            "mode": retrieval_mode,
            "k": retrieval_k,
            "require_input": bool(optional(cfg, "retrieval.require_input")),
        },
        "generation": generation,
        "generation_overrides": generation_overrides,
        "loader": {**loader, "quantization": quantization},
        "few_shot": few_shot_cfg,
        # The EFFECTIVE block the run applied: the model folder's own post_process with the
        # shared config's scaffold markers appended (issue #60). Both inputs are recorded
        # beside it, so scripts/reparse_decompositions.py can tell what a run cut at.
        "post_process": post_cfg,
        "post_process_model_folder": model_post_cfg,
        "step_parser": {"scaffold_truncate_at": scaffold_truncate_at},
        "shared_config": cfg.get("_config_path"),
        "model_config": model_cfg.get("_config_path"),
        # What the prompts_log of this run contains, so a later reader can tell an empty
        # anchor lookup ("this run predates anchor logging") from a failed one.
        "logging": {
            "prompt_log_every": prompt_log_every,
            "anchor_ids_file": require(cfg, "logging.anchor_ids_file"),
            "anchor_ids_file_resolved": str(anchor_ids_path) if anchor_ids_path else None,
            # Content address, as for every other consumed input (prompt_sha256,
            # retrieval.input_sha256): the anchor list is frozen (ADR 0033) and a run that
            # silently inspected a different 45 must be detectable from its snapshot alone.
            "anchor_ids_file_sha256": (
                sha256_file(anchor_ids_path) if anchor_ids_path else None
            ),
            "anchor_ids_count": len(anchor_ids),
        },
        "output_root": str(output_root),
        "dry_run": args.dry_run,
    }
    if args.weight_edit:
        # Only present when the flag is given, so a run without it writes exactly the
        # snapshot it wrote before the flag existed.
        snapshot["weight_edit_spec"] = args.weight_edit
    print(
        f"Starting decomposer run {current_run_id} (condition={condition_name}, "
        f"guided={guided}, stop_after_step_lines={stop_after_step_lines}, "
        f"adapter={args.adapter}, no_few_shot={bool(args.no_few_shot)}, "
        f"dry_run={args.dry_run})"
    )
    print(json.dumps(snapshot, indent=2, default=str))

    data_root = Path(paths_cfg["data_root_resolved"])

    # ---- few-shot machinery (only when the prompt actually takes examples) ----
    # few_shot_enabled was computed above, next to the adapter prompt-parity guard that
    # compares it against the adapter's training record.
    few_shot_k = int(require(few_shot_cfg, "k"))
    few_shot_data: dict = {}
    decomposer_items: list[dict] = []
    decomposer_embeddings = None
    embed_model = None
    embed_size_record: dict[str, Any] | None = None
    mask_fn: Callable[[str], str] | None = None
    few_shot_source_mode = "disabled_by_no_few_shot" if args.no_few_shot else "disabled"
    # A model whose prompt carries its examples inline (few_shot.enabled false, no
    # "{few_shot_examples}" placeholder) cannot have them removed by a flag. Say so rather
    # than let a run be labelled zero-shot when its prompt is not.
    no_few_shot_ineffective = bool(
        args.no_few_shot and "{few_shot_examples}" not in prompt_template
    )
    if no_few_shot_ineffective:
        print(
            f"WARNING: --no-few-shot has no effect for model {args.model!r}: its prompt "
            f"({prompt_file}) has no '{{few_shot_examples}}' placeholder, so any examples "
            "it shows are written into the prompt text itself."
        )

    if few_shot_enabled:
        pool_path = resolve_path(require(paths_cfg, "repo." + require(cfg, "few_shot_pool_key")), _REPO_ROOT)
        if pool_path.exists():
            few_shot_data = json.loads(pool_path.read_text(encoding="utf-8"))
        few_shot_source_mode = "reranked" if retrieval_input else "similarity_or_random"

        if not retrieval_input and not args.dry_run and pool_path.exists():
            from entity_masking import build_masker_from_config
            from pool_embeddings import get_decomposer_pool_embeddings

            mask_cfg = load_config(require(cfg, "masking_config"))
            kb_path = resolve_path(
                require(paths_cfg, "datasets." + require(mask_cfg, "kb_path_key")), data_root
            )
            corpus_paths = [
                resolve_path(p, data_root) for p in require(mask_cfg, "corpus_data_paths")
            ] + [resolve_path(p, _REPO_ROOT) for p in require(mask_cfg, "corpus_repo_paths")]
            mask_fn = build_masker_from_config(
                mask_cfg, kb_path=kb_path, corpus_paths=corpus_paths, corpus_root=data_root
            )
            cache_dir = resolve_path(
                require(paths_cfg, "datasets." + require(cfg, "embedding_cache_key")), data_root
            )
            print(f"Loading decomposer pool embeddings ({embed_key}, masked)...")
            decomposer_items, decomposer_embeddings, embed_model = get_decomposer_pool_embeddings(
                pool_path, cache_dir=cache_dir, model_id=embed_model_id
            )
            # The bi-encoder is a loaded model too: assert it against the ceiling, the
            # same way check_pool_coverage.py and test_similarity_router.py do. Without
            # this, the similarity path was the one model load in the pipeline that
            # escaped the check.
            embed_size_record = assert_within_ceiling(
                embed_model, component="retrieval", model_id=embed_model_id, limits=limits
            )

    # ---- inference rows ----
    inference_rows: list[dict] = []
    self_excluded_rows = 0
    self_excluded_examples = 0
    if retrieval_input:
        assert retrieval_path is not None  # resolved and hashed above
        rows = load_jsonl(retrieval_path)
        if not rows:
            raise SystemExit(f"no rows in retrieval input: {retrieval_path}")
        # Declared in both configs; null means "refuse an unparseable hop depth" rather than
        # "guess", so the key is still required to be present.
        hop_fallback = require(cfg, "retrieval.hop_fallback")
        unparseable: list[str] = []
        for row in rows:
            question = row.get("query_question")
            if not isinstance(question, str) or not question.strip():
                continue
            hop = parse_hop_from_id(row.get("query_id"))
            if hop is None:
                # A guided arm would inject `hop_fallback` as if it were the gold hop count,
                # i.e. silently mislabel the oracle. And with a pinned evaluation set every
                # id parses, so an id that does not is a sign the input is not that set.
                if guided or hop_fallback is None:
                    unparseable.append(str(row.get("query_id")))
                    continue
                hop = int(hop_fallback)
            examples: list[dict] = []
            if few_shot_enabled:
                examples, dropped = examples_from_reranked_row(
                    row,
                    retrieval_mode,
                    retrieval_k,
                    exclude_query_id=row.get("query_id"),
                    exclude_question=question,
                )
                if dropped:
                    self_excluded_rows += 1
                    self_excluded_examples += dropped
            inference_rows.append(
                {
                    "query_id": row.get("query_id"),
                    "question": question,
                    # hop_count is the number the PROMPT will state; gold_hop_count is the
                    # query's own depth, which is what the per-hop reporting and the pinned
                    # eval-set assertion are counted on. They are the same number in every
                    # arm but the router-guided one, where the join below overwrites the
                    # first and leaves the second alone.
                    "hop_count": hop,
                    "gold_hop_count": hop,
                    "retrieval_examples": examples,
                }
            )
        if unparseable:
            shown = ", ".join(unparseable[:10]) + (" ..." if len(unparseable) > 10 else "")
            raise SystemExit(
                f"{len(unparseable)} row(s) in {retrieval_path} have a query_id whose hop "
                f"depth cannot be parsed (expected an id like '2hop__...'): {shown}\n"
                + (
                    "The gold hop count is what the guided arm injects, so guessing it from "
                    "'retrieval.hop_fallback' would file a wrong hop count as the oracle."
                    if guided
                    else "This config sets 'retrieval.hop_fallback' to null, so an "
                    "unparseable hop depth is a refusal rather than a guess: the hop depth "
                    "is what the per-hop reporting and the pinned-set check are counted on."
                )
            )
        if not inference_rows:
            raise SystemExit(f"retrieval input has no valid query_question rows: {retrieval_path}")
        if sample_size:
            inference_rows = inference_rows[: int(sample_size)]
        print(
            f"Loaded {len(inference_rows)} retrieval rows from {retrieval_path} "
            f"(mode={retrieval_mode}, k={retrieval_k})"
        )
    else:
        template = require(paths_cfg, "datasets." + require(cfg, "questions_template_key"))
        questions_format = require(cfg, "questions_format")
        question_field = id_field = ""
        if questions_format == "jsonl":
            question_field = require(cfg, "questions_jsonl.question_field")
            id_field = require(cfg, "questions_jsonl.id_field")
        rng = new_rng(seed)
        for hop in hops:
            items = load_question_items(
                resolve_path(template.format(hop=hop), data_root),
                questions_format=questions_format,
                question_field=question_field,
                id_field=id_field,
            )
            if sample_size:
                items = rng.sample(items, min(len(items), int(sample_size)))
            for item in items:
                inference_rows.append(
                    {
                        "query_id": item["query_id"],
                        "question": item["question"],
                        # Guided runs inject this hop count: it is the gold depth of the
                        # file the question was read from, not a model prediction - unless
                        # the arm's hop source is a router predictions file, which the join
                        # below applies to `hop_count` only.
                        "hop_count": hop,
                        "gold_hop_count": hop,
                        "retrieval_examples": [],
                    }
                )
        if not inference_rows:
            raise SystemExit(
                f"no questions loaded from {data_root} (expected {template} for hops {hops}); "
                "set data_root in configs/paths.json"
            )
        print(f"Loaded {len(inference_rows)} total questions.")

    # The router-guided arm (issue #27): the prompt's hop count comes from the router's
    # predictions, joined by query id. Done here - after the rows exist, before any model is
    # loaded - so a predictions file that does not cover this run is a refusal that costs no
    # GPU time.
    if hop_predictions_path is not None:
        predicted_hops = load_predicted_hops(
            hop_predictions_path,
            id_field=hop_source_record["id_field"],
            hop_field=hop_source_record["hop_field"],
        )
        hop_source_record["join"] = join_predicted_hops(
            inference_rows,
            predicted_hops,
            predictions_path=hop_predictions_path,
            id_field=hop_source_record["id_field"],
        )
        snapshot["hop_source"] = hop_source_record
        print(f"[decomposer] hop source: {json.dumps(hop_source_record, default=str)}")

    # The evaluation set this arm was actually asked to decompose: after any `sample_size`
    # restriction (which a run on the pinned set leaves null), before the `--dry-run` limit,
    # which only shortens the prompt-assembly pass. Three conditions are comparable only if
    # these are the same across them - for the pinned MuSiQue set of ADR 0007, 200 rows per
    # hop for hops 2/3/4, 600 ids in total, and *those* 600 ids.
    #
    # Counted on the GOLD depth, never on the prompt's: a router that predicts 3 for a 2-hop
    # question must not move that question into the 3-hop row of the table, or the pinned-set
    # assertion would fail on a correctly loaded set and the per-hop numbers would be filed
    # under a prediction.
    # exp-045 (ADR 0051): the variant may require the few-shot pool to share no question with
    # the questions this run decomposes. Checked here, before any model loads.
    if prompt_variant is not None and prompt_variant["assert_pool_disjoint_from_eval"]:
        if not few_shot_data:
            raise SystemExit(
                "prompt_variant.assert_pool_disjoint_from_eval is set but no few-shot pool was loaded"
            )
        checked = assert_pool_disjoint(
            [it.get("question") for it in all_pool_items(few_shot_data)],
            [r["question"] for r in inference_rows],
            src=require(cfg, "few_shot_pool_key"),
        )
        snapshot["prompt_variant_pool_overlap"] = {
            "pool_questions_checked": checked,
            "eval_questions_checked": len(inference_rows),
            "overlap": 0,
        }
        print(f"[decomposer] few-shot pool vs this run's questions: 0 overlap ({checked} pool questions)")

    rows_loaded_total = len(inference_rows)
    rows_loaded_per_hop = {
        str(hop): sum(1 for r in inference_rows if r["gold_hop_count"] == hop)
        for hop in sorted({r["gold_hop_count"] for r in inference_rows})
    }
    loaded_ids = {str(r["query_id"]) for r in inference_rows if r["query_id"] is not None}
    distinct_query_ids = len(loaded_ids)
    if args.eval_set is not None:
        # A NAMED non-pinned set (issue #56, ADR 0038), selected explicitly. It replaces the
        # pinned-set assertion for this run only; it is asserted by id just as strictly.
        from eval_sets import assert_named_eval_set, load_named_eval_set

        eval_set_record = assert_named_eval_set(
            loaded_ids,
            rows_loaded_per_hop,
            rows_loaded_total,
            load_named_eval_set(args.eval_set, paths_cfg),
            allow_mismatch=args.allow_unpinned_eval_set,
            source=str(retrieval_path) if retrieval_input else "questions_template_key",
            component="decomposer",
            allow_flag="--allow-unpinned-eval-set",
        )
    else:
        pinned_ids: set[str] = set()
        pinned_files: list[str] = []
        pinned_id_problems: list[str] = []
        if optional(cfg, "eval_rows_per_hop") is not None:
            pinned_ids, pinned_files, pinned_id_problems = load_pinned_eval_ids(
                paths_cfg, cfg, hops, data_root
            )
        eval_set_record = assert_pinned_eval_set(
            rows_loaded_per_hop,
            rows_loaded_total,
            cfg=cfg,
            hops=hops,
            allow_unpinned=args.allow_unpinned_eval_set,
            source=str(retrieval_path) if retrieval_input else "questions_template_key",
            loaded_ids=loaded_ids,
            pinned_ids=pinned_ids,
            pinned_files=pinned_files,
            pinned_id_problems=pinned_id_problems,
        )
    eval_set_record["rows_loaded_total"] = rows_loaded_total
    eval_set_record["rows_loaded_per_hop"] = rows_loaded_per_hop
    eval_set_record["distinct_query_ids"] = distinct_query_ids
    snapshot["evaluation_set"] = eval_set_record
    # Stated, not assumed: with no few-shot block in the prompt (or --no-few-shot) there is
    # nothing to self-exclude, and claiming the guard was "enabled" would overstate it.
    snapshot["few_shot_self_exclusion"] = {
        "enabled": bool(few_shot_enabled),
        "by": ["pool_id == query_id", "normalized pool_question == normalized query"],
        "note": (
            "an exemplar that is the query itself is dropped from the ranked list before the "
            "top-k is taken, on the reranked, bi-encoder and random paths"
            if few_shot_enabled
            else "no few-shot examples were selected in this run, so there was nothing to "
            "self-exclude"
        ),
    }
    print(f"Evaluation set: {json.dumps(eval_set_record, default=str)}")

    if args.dry_run:
        inference_rows = inference_rows[: max(0, args.dry_run_limit)]

    # ---- resume key: checked BEFORE the model loads, so a refused resume costs nothing ----
    git_record = git_provenance()
    this_key = resume_key(
        git_commit=git_record.get("commit"),
        git_dirty_files=git_record.get("dirty_files"),
        effective_template_sha256=hashlib.sha256(prompt_template.encode("utf-8")).hexdigest(),
        seed=seed,
        model=args.model,
        model_id=require(model_cfg, "model_id"),
        adapter=args.adapter,
        no_few_shot=bool(args.no_few_shot),
        condition=condition_name,
        condition_settings=condition,
        guided=guided,
        quantization=quantization,
        few_shot_ordering=few_shot_ordering,
        few_shot_ordering_seed=few_shot_ordering_seed,
        retrieval_sha256=retrieval_sha256,
        retrieval_mode=retrieval_mode,
        retrieval_k=retrieval_k,
        hop_predictions_sha256=hop_source_record.get("predictions_file_sha256"),
        generation=generation,
        post_process=post_cfg,
        stop_after_step_lines=stop_after_step_lines,
        dry_run=bool(args.dry_run),
        query_ids=[str(r["query_id"]) for r in inference_rows],
        **({"prompt_variant": prompt_variant} if prompt_variant else {}),
    )
    resumed_rows: dict[str, dict] = {}
    if args.resume is not None:
        if any(r["query_id"] is None for r in inference_rows):
            raise SystemExit("--resume needs a query id on every row")
        recorded = json.loads((output_dir / RESUME_KEY_FILE).read_text(encoding="utf-8"))
        differ = sorted(k for k in set(recorded) | set(this_key) if recorded.get(k) != this_key.get(k))
        if differ:
            raise SystemExit(
                f"--resume refused: this invocation differs from the run in {output_dir} on "
                f"{differ}. A resumed run must be the same run."
            )
        resumed_rows = load_partial_results(
            output_dir, expected_ids=[str(r["query_id"]) for r in inference_rows]
        )
        print(
            f"[decomposer] --resume: {len(resumed_rows)} of {len(inference_rows)} rows already "
            f"finished in {output_dir}; generating the rest"
        )
        snapshot["resume"] = {
            "resumed": True,
            "rows_from_partial": len(resumed_rows),
            "resume_attempt_run_id": current_run_id,
        }
        snapshot["run_id"] = output_dir.name
        snapshot["output_root"] = str(output_root)

    # ---- model ----
    model = tokenizer = None
    size_record = unasserted_note("decomposer", require(model_cfg, "model_id"))
    adapter_base_model_record: dict[str, Any] | None = None
    weight_edit_record: dict[str, Any] | None = None
    if args.weight_edit:
        # Validate the spec up front, dry runs included, so a bad spec fails before any
        # weights load (ADR 0016 style).
        from weight_space_repair import apply_edit_spec, load_spec

        load_spec(args.weight_edit)
    if not args.dry_run:
        model_id = require(model_cfg, "model_id")
        print(f"Loading model: {model_id} on {device} (quantization={quantization}) ...")
        tokenizer, model = load_model(model_id, loader, device, quantization)
        if args.adapter:
            print(f"Attaching LoRA adapter: {args.adapter}")
            model, adapter_base_model_record = attach_adapter(
                model, args.adapter, model_id=model_id
            )
            model_id = f"{model_id}+adapter"
        if args.weight_edit:
            model, weight_edit_record = apply_edit_spec(
                model, args.weight_edit, eos_token_id=int(tokenizer.eos_token_id)
            )
            model_id = f"{model_id}+weight_edit:{weight_edit_record['label']}"
        # With an adapter attached this counts base + adapter parameters, which is the
        # thing the ~8B ceiling is about.
        size_record = assert_within_ceiling(
            model, component="decomposer", model_id=model_id, limits=limits
        )

    # ---- inference ----
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = output_dir / "prompts_log"
    prompts_dir.mkdir(exist_ok=True)
    if args.resume is None:
        (output_dir / RESUME_KEY_FILE).write_text(
            json.dumps(this_key, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    partial_handle = open(output_dir / PARTIAL_RESULTS_FILE, "a", encoding="utf-8")

    results: list[dict] = []
    fallback_rng = new_rng(seed)
    print("Assembling prompts..." if args.dry_run else "Running inference...")
    progress_every = int(require(cfg, "progress_every"))

    # How many anchor prompts this run OUGHT to write: the anchor ids that are actually
    # among the rows it will process. Not 45 on a --dry-run-limit smoke run, and not 45 for
    # a run over a different question set. Asserted against the count actually written once
    # the loop finishes, so a silent naming or join drift cannot pass as coverage.
    anchor_ids_in_rows = {
        str(r.get("query_id"))
        for r in inference_rows
        if r.get("query_id") is not None and str(r.get("query_id")) in anchor_ids
    }
    anchor_prompts_logged = 0
    # The 'shuffled' ordering's by-chance coincidences (issue #60): a permutation of k
    # exemplars equals as_is or reversed with probability 1/k! each, and such a row is not a
    # shuffled presentation at all. Counted, not dropped.
    shuffle_tally = {
        "rows_with_k_at_least_2": 0,
        "equal_to_as_is": 0,
        "equal_to_reversed": 0,
        "rows_with_k_below_2": 0,
    }

    for i, row in enumerate(inference_rows):
        question = row["question"]
        # The hop count the prompt states (the gold depth, or the router's prediction);
        # `gold_hop_count` is what the row is filed under.
        hop = row["hop_count"]
        gold_hop = row["gold_hop_count"]
        if (i + 1) % progress_every == 0:
            print(f"Processed {i + 1}/{len(inference_rows)}...")

        hop_input = hop if guided else None
        sampled_with_scores: list[tuple[dict, float]] = []
        retrieved = row.get("retrieval_examples") or []
        sampled: list[dict] = []
        source = "none"
        single_step_status: str | None = None

        if few_shot_enabled:
            if retrieved:
                sampled = retrieved
                source = "reranked"
            elif decomposer_items and decomposer_embeddings is not None and embed_model and mask_fn:
                from pool_embeddings import top_k_similar_decomposer

                guarantee = bool(prompt_variant and prompt_variant["few_shot_min_single_step"])
                similar = top_k_similar_decomposer(
                    mask_fn(question),
                    decomposer_items,
                    decomposer_embeddings,
                    embed_model,
                    model_id=embed_model_id,
                    # exp-045: the guarantee needs the whole ranking; its first k entries are
                    # exactly the plain top-k (same scores, same stable sort).
                    k=len(decomposer_items) if guarantee else few_shot_k,
                    # Same self-exclusion as the reranked path: the query may not be its own
                    # few-shot example. Harmless while the pool is MuSiQue train and the
                    # queries are dev; leakage the moment a pool is drawn from the same split.
                    exclude_question=question,
                    exclude_ids=[row.get("query_id")] if row.get("query_id") else None,
                )
                if guarantee:
                    similar, single_step_status = ensure_single_step_exemplar(
                        similar, few_shot_k, lambda ex: exemplar_gold_hop_count(ex) == 1
                    )
                sampled = [it for it, _ in similar]
                sampled_with_scores = similar
                source = "similarity"
            elif few_shot_data:
                sampled = sample_few_shot_combined(
                    few_shot_data, few_shot_k, fallback_rng, exclude_question=question
                )
                source = "random"
        if prompt_variant and prompt_variant["few_shot_min_single_step"] and single_step_status is None:
            single_step_status = "not_similarity_path"

        few_shot_str = (
            format_few_shot_examples(
                sampled,
                hop_input,
                exemplar_hop_mode=exemplar_hop_mode,
                ordering=few_shot_ordering,
                ordering_seed=few_shot_ordering_seed,
                query_id=row.get("query_id"),
                count_first=bool(count_first),
            )
            if sampled
            else ""
        )
        permutation: list[int] | None = None
        if few_shot_ordering == "shuffled" and sampled:
            permutation = shuffled_permutation(
                len(sampled), few_shot_ordering_seed, str(row.get("query_id"))
            )
            if len(permutation) < 2:
                shuffle_tally["rows_with_k_below_2"] += 1
            else:
                shuffle_tally["rows_with_k_at_least_2"] += 1
                shuffle_tally["equal_to_as_is"] += permutation == list(range(len(permutation)))
                shuffle_tally["equal_to_reversed"] += permutation == list(
                    range(len(permutation) - 1, -1, -1)
                )
        if str(row.get("query_id")) in resumed_rows:
            # Finished in an earlier attempt: keep its row exactly as recorded, and count its
            # anchor prompt file if that attempt wrote one.
            for log_path in select_prompt_log_paths(
                prompts_dir,
                position=i + 1,
                gold_hop=gold_hop,
                query_id=row.get("query_id"),
                prompt_log_every=prompt_log_every,
                anchor_ids=anchor_ids,
                dry_run=args.dry_run,
            ):
                if log_path.name.startswith(ANCHOR_PROMPT_PREFIX) and log_path.exists():
                    anchor_prompts_logged += 1
            results.append(resumed_rows[str(row.get("query_id"))])
            continue
        cost: dict[str, Any] = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "latency_seconds": None,
        }

        if prompt_style == "chat_template":
            messages = build_chat_messages(
                prompt_template,
                marker=chat_marker,
                question=question,
                hop_count=hop_input,
                few_shot_examples=few_shot_str,
                unguided_hop_placeholder=unguided_hop_placeholder,
            )
            if args.dry_run:
                rendered = json.dumps(messages, ensure_ascii=False, indent=2)
                gen = None
            else:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(require(model_cfg, "chat_template.enable_thinking")),
                )
                gen = generate(
                    rendered,
                    model,
                    tokenizer,
                    device,
                    generation,
                    post_cfg=post_cfg,
                    max_step_lines=stop_after_step_lines,
                )
        else:
            rendered = fill_template(
                prompt_template,
                question=question,
                hop_count=hop_input,
                few_shot_examples=few_shot_str,
                unguided_hop_placeholder=unguided_hop_placeholder,
            )
            gen = (
                None
                if args.dry_run
                else generate(
                    rendered,
                    model,
                    tokenizer,
                    device,
                    generation,
                    post_cfg=post_cfg,
                    max_step_lines=stop_after_step_lines,
                )
            )
        decomposition = gen["decomposition"] if gen else ""
        step_lines_row = gen["step_lines"] if gen else 0
        cf_parse: CountFirstParse | None = None
        if count_first and gen:
            # The count line is removed BEFORE anything is recorded as the decomposition,
            # so the evaluator scores the steps only. A row with no readable count is kept
            # and scored like any other; its status is counted in metrics.json.
            cf_parse = parse_count_first(decomposition)
            decomposition = cf_parse.steps_text
            step_lines_row = step_line_count(decomposition)
        if gen:
            cost = {k: gen[k] for k in cost}

        log_paths = select_prompt_log_paths(
            prompts_dir,
            position=i + 1,
            gold_hop=gold_hop,
            query_id=row.get("query_id"),
            prompt_log_every=prompt_log_every,
            anchor_ids=anchor_ids,
            dry_run=args.dry_run,
        )
        if log_paths:
            masked_q = mask_fn(question) if mask_fn else "N/A"
            header = [
                "--- Log Header ---",
                f"Question (original): {question}",
                f"Question (masked): {masked_q}",
                f"Gold hop count: {gold_hop}",
                f"Hop count in prompt: {hop_input} "
                f"(source: {hop_source_record['source']})",
                f"Few-shot source: {source} (k={len(sampled)})",
                # So a single logged prompt is attributable to its ordering arm without
                # opening metrics.json: the A5 arms differ in nothing else, and a prompt
                # read on its own otherwise cannot say which one it came from.
                f"Few-shot ordering: {few_shot_ordering} ({few_shot_ordering_source})"
                + (
                    f", ordering seed {few_shot_ordering_seed}, permutation of the "
                    f"retrieval-rank order {permutation}"
                    if few_shot_ordering_seed is not None
                    else ""
                ),
            ]
            # Ordered with the same function the prompt body uses, so the numbered list
            # below is in the order the exemplars actually appear in the prompt rather than
            # in selection order. Empty on the reranked path (no per-candidate scores).
            for j, (item, score) in enumerate(
                order_few_shot_examples(
                    sampled_with_scores,
                    few_shot_ordering,
                    ordering_seed=few_shot_ordering_seed,
                    query_id=row.get("query_id"),
                ),
                start=1,
            ):
                header.append(
                    f"  {j}. sim={score:.4f} | masked={item.get('masked')} | question={item.get('question')}"
                )
            if not sampled_with_scores:
                header.append("  (no similarity scores available)")
            # Identical dump shape in every arm: the raw generation, then the recorded
            # decomposition. Without the raw text, an output that the token budget cut off
            # cannot be told from one the model chose to end - and only one of those is
            # evidence about hop ignorance.
            log_text = (
                "\n".join(header)
                + f"\n\n--- Prompt ({prompt_style}) ---\n"
                + rendered
                + "\n--- Raw generation ---\n"
                + (gen["text"] if gen else "")
                + "\n--- Response ---\n"
                + decomposition
                + "\n"
            )
            # The positional file and the anchor file are byte-identical by construction:
            # one text, written to both names. An anchor prompt can therefore never drift
            # from the every-Nth prompt of the same row.
            for log_path in log_paths:
                log_path.write_text(log_text, encoding="utf-8")
                if log_path.name.startswith(ANCHOR_PROMPT_PREFIX):
                    anchor_prompts_logged += 1

        results.append(
            {
                "query_id": row.get("query_id"),
                "question": question,
                # Unchanged meaning for every consumer: the query's GOLD hop depth. What the
                # prompt actually stated is `prompt_hop_count` (null in an unguided arm), and
                # `hop_count_source` says where that number came from.
                "hop_count": gold_hop,
                "prompt_hop_count": hop_input,
                "hop_count_source": hop_source_record["source"],
                "decomposition": decomposition,
                "few_shot_source": source,
                # Same fields in all three arms, whether or not a cap applies. The raw
                # generation is kept because `decomposition` may have been trimmed.
                "decomposition_raw": gen["text"] if gen else "",
                "step_lines": step_lines_row,
                "hit_max_new_tokens": gen["hit_max_new_tokens"] if gen else None,
                "stopped_at_step_line_cap": gen["stopped_at_step_line_cap"] if gen else None,
                **cost,
                # Only on a seeded ordering, so an as_is / reversed results.json keeps its
                # schema byte for byte: the seed and the permutation of the retrieval-rank
                # order this row's prompt showed (issue #60).
                **(
                    {
                        "few_shot_ordering_seed": few_shot_ordering_seed,
                        "few_shot_permutation": permutation,
                    }
                    if few_shot_ordering_seed is not None
                    else {}
                ),
                # Only on a count-first arm (exp-037), so every other results.json keeps its
                # schema. Null on a dry run, which generates nothing to parse.
                **(
                    {
                        "count_first_status": cf_parse.status if cf_parse else None,
                        "count_first_predicted_hops": (
                            cf_parse.predicted_hops if cf_parse else None
                        ),
                        "count_first_line": cf_parse.count_line if cf_parse else None,
                        "count_first_extra_count_lines": (
                            cf_parse.extra_count_lines if cf_parse else None
                        ),
                    }
                    if count_first
                    else {}
                ),
                # Only on a prompt-variant arm with the single-step guarantee (exp-045).
                **(
                    {"few_shot_single_step_guarantee": single_step_status}
                    if prompt_variant and prompt_variant["few_shot_min_single_step"]
                    else {}
                ),
            }
        )

        append_partial_row(partial_handle, results[-1])

    partial_handle.close()

    # The anchor sheet's coverage claim is only worth something if it is checked. It is
    # checked, but NOT here: the refusal is deferred to the very end of the run, after
    # results.json and the run artifacts are on disk. A mismatch means the anchor *naming*
    # drifted, which says nothing about the generations - and on a real (non-dry) run those
    # generations are hours of GPU time that must not be thrown away to report a logging
    # defect. The counts go into metrics.json either way, so the defect is recorded in the
    # artifact even for the run that then exits non-zero.
    anchor_count_mismatch = anchor_prompts_logged != len(anchor_ids_in_rows)
    print(
        f"[decomposer] anchor prompts logged: {anchor_prompts_logged}/"
        f"{len(anchor_ids_in_rows)} anchor ids present in this run's "
        f"{len(inference_rows)} rows (anchor list: {anchor_ids_path or 'disabled'})"
    )

    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    empty = sum(1 for r in results if not r["decomposition"])
    step_line_counts = [step_line_count(r["decomposition"]) for r in results]
    metrics = {
        "dry_run": args.dry_run,
        "total_rows": len(results),
        "rows_loaded_total": rows_loaded_total,
        "rows_loaded_per_hop": rows_loaded_per_hop,
        "distinct_query_ids": distinct_query_ids,
        "evaluation_set": eval_set_record,
        "rows_with_empty_decomposition": empty,
        # The 45-item hand-inspection set (ADR 0033). `anchor_prompts_logged` is how many
        # of this run's rows had their full prompt written to prompts_log under their query
        # id; `anchor_prompts_expected` is how many anchor ids were in the rows at all, so
        # the two disagreeing is a defect and not a smaller eval set. 0/0 with a null
        # `logging.anchor_ids_file` means anchor logging is off for this config, which is
        # the MetaQA case - the 45 are MuSiQue ids.
        "anchor_prompts_logged": anchor_prompts_logged,
        "anchor_prompts_expected": len(anchor_ids_in_rows),
        "anchor_ids_total": len(anchor_ids),
        "few_shot_enabled": few_shot_enabled,
        "few_shot_source_mode": few_shot_source_mode,
        "few_shot_source_counts": {
            src: sum(1 for r in results if r["few_shot_source"] == src)
            for src in sorted({r["few_shot_source"] for r in results})
        },
        # Only with a prompt variant (exp-045): how often the single-step guarantee swapped an
        # exemplar in, so the arm's few-shot change is countable from its metrics alone.
        **(
            {
                "prompt_variant": prompt_variant["name"],
                "few_shot_single_step_guarantee_counts": {
                    st: sum(1 for r in results if r.get("few_shot_single_step_guarantee") == st)
                    for st in sorted({str(r.get("few_shot_single_step_guarantee")) for r in results})
                },
            }
            if prompt_variant
            else {}
        ),
        "few_shot_self_exclusion": {
            "enabled": bool(few_shot_enabled),
            "rows_with_a_self_example_dropped": self_excluded_rows,
            "self_examples_dropped": self_excluded_examples,
            "note": (
                "counted on the reranked retrieval path only (the bi-encoder and random "
                "paths exclude by filtering, without a counter)"
            ),
        },
        "condition": condition_name,
        "guided": guided,
        # Where the prompt's hop count came from, with the join counts when it came from a
        # router: a metrics file read on its own has to say whether it is the oracle arm or
        # the routed one, and which predictions file produced it.
        "hop_source": hop_source_record,
        "stop_after_step_lines": stop_after_step_lines,
        # exp-037: the self-predicted count's accuracy vs the gold hop count, its agreement
        # with the steps actually emitted, and how many rows had no readable count (kept and
        # scored, never dropped). Only on a count-first arm; null on a dry run.
        **(
            {
                "count_first": (
                    summarize_count_first(results) if not args.dry_run else None
                ),
                "count_first_settings": count_first_record,
            }
            if count_first
            else {}
        ),
        # Two different questions, deliberately reported separately:
        #   rows_at_step_line_cap        - how many decompositions HAVE cap-many steps, by the
        #                                  evaluator's step normalization (src/step_lines.py).
        #                                  A model that emits exactly 8 steps by itself counts.
        #   rows_stopped_at_step_line_cap - how many generations the StoppingCriteria actually
        #                                  cut off, read from the criterion's own state. This
        #                                  is the causal number; the one above is not.
        "rows_at_step_line_cap": (
            sum(1 for n in step_line_counts if n >= stop_after_step_lines)
            if stop_after_step_lines and not args.dry_run
            else None
        ),
        "rows_stopped_at_step_line_cap": (
            sum(1 for r in results if r["stopped_at_step_line_cap"])
            if stop_after_step_lines and not args.dry_run
            else None
        ),
        # Token-budget truncation, reported for every arm. In the two uncapped arms
        # max_new_tokens is the only bound on a runaway decomposition, so a row that hit it
        # is a length-truncated output, not a decomposition the model finished.
        "max_new_tokens": int(require(generation, "max_new_tokens")),
        "rows_at_max_new_tokens": (
            sum(1 for r in results if r["hit_max_new_tokens"]) if not args.dry_run else None
        ),
        "step_lines_per_row_total": sum(step_line_counts) if not args.dry_run else None,
        "truncation_definitions": {
            "rows_at_step_line_cap": (
                "rows whose recorded decomposition has at least stop_after_step_lines steps "
                "under src/step_lines.py::split_step_lines - a property of the output, not "
                "evidence that the cap intervened"
            ),
            "rows_stopped_at_step_line_cap": (
                "rows where the step-line StoppingCriteria fired during decoding (read from "
                "the criterion's state): the generation was cut off by the cap"
            ),
            "rows_at_max_new_tokens": (
                "rows whose completion reached generation.max_new_tokens, i.e. the token "
                "budget ended the generation"
            ),
        },
        "seed": seed,
        # Which exemplar-hop rule produced these numbers. In the config snapshot too, but a
        # metrics file read on its own has to state the rule its numbers were scored under.
        "few_shot_exemplar_hop_count": exemplar_hop_mode,
        # Same reasoning for the exemplar ORDER: the A5 arms differ in nothing else, so a
        # metrics file that does not name its ordering cannot be told from its comparator.
        "few_shot_ordering": few_shot_ordering,
        "few_shot_ordering_source": few_shot_ordering_source,
        "few_shot_ordering_seed": few_shot_ordering_seed,
        # Null unless the ordering is shuffled: how many rows' permutation happened to equal
        # as_is or reversed (each 1/k! per row).
        "few_shot_shuffle_coincidences": (
            shuffle_tally if few_shot_ordering == "shuffled" else None
        ),
        **adapter_record,
        "adapter_prompt_parity": adapter_prompt_parity,
        "adapter_base_model": adapter_base_model_record,
        "no_few_shot_ineffective": no_few_shot_ineffective,
        "model_size": size_record,
        "embedding_model_size": embed_size_record,
        # Cost sits in the same metrics file as quality on purpose: a fine-tuned arm that
        # wins on step F1 while costing three times the tokens is a different conclusion
        # from one that wins for free, and that can only be argued if both are recorded.
        "cost": cost_summary(results),
        "results_path": str(output_dir / "results.json"),
    }
    if args.weight_edit:
        # Absent without the flag (see the snapshot above). On a --dry-run the spec was
        # validated but nothing was loaded, so the record is null.
        metrics["weight_edit"] = weight_edit_record
    if args.dry_run:
        metrics["generation_truncation_note"] = (
            "unmeasured: --dry-run generates nothing, so rows_at_max_new_tokens, "
            "rows_at_step_line_cap and the step-line counts are null"
        )
    if no_few_shot_ineffective:
        metrics["no_few_shot_note"] = (
            f"--no-few-shot was passed but the prompt ({prompt_file}) has no "
            "'{few_shot_examples}' placeholder, so this run is not necessarily zero-shot: "
            "any examples the prompt shows are part of its text."
        )
    if args.adapter and adapter_base_model_record is None:
        metrics["adapter_base_model_note"] = (
            "unasserted: no model was loaded in this run (--dry-run), so the adapter's "
            "base_model_name_or_path was not checked against model_id"
        )
    if embed_size_record is None:
        metrics["embedding_model_size_note"] = (
            "no bi-encoder was loaded in this run (retrieval input supplied, few-shot "
            "disabled, or --dry-run), so its parameter count is unmeasured"
        )
    if args.dry_run:
        metrics["decomposition_quality"] = None
        metrics["decomposition_quality_note"] = (
            "unmeasured: --dry-run assembles prompts only. Score predictions with "
            "scripts/musique_decompositions_evaluator.py."
        )

    write_run_artifacts(
        output_dir,
        config_snapshot=snapshot,
        metrics=metrics,
        note_title=f"Decomposer {'dry run' if args.dry_run else 'run'} - {current_run_id}",
        note_lines=[
            f"- Model folder: `{args.model}`"
            + ("" if not args.dry_run else " (model not loaded)"),
            *adapter_note_lines(
                adapter=args.adapter,
                no_few_shot=bool(args.no_few_shot),
                parity=adapter_prompt_parity,
                base_model=adapter_base_model_record,
                base_model_note=metrics.get("adapter_base_model_note"),
            ),
            f"- Prompt: `{prompt_path}` (style: {prompt_style})",
            f"- Condition: {condition_name or 'none (no conditions block)'}; guided: {guided}; "
            f"step-line cap: {stop_after_step_lines or 'none'}; seed: {seed}",
            (
                f"- Hop count in the prompt: {hop_source_record['source']} - "
                f"`{hop_source_record.get('predictions_file_resolved')}` (sha256 "
                f"`{hop_source_record['predictions_file_sha256']}`), joined on "
                f"`{hop_source_record['id_field']}`: "
                f"{hop_source_record['join']['rows_joined']} row(s), "
                f"{hop_source_record['join']['rows_agreeing_with_gold_hop']} agreeing with "
                f"the gold depth"
                if hop_source_record["source"] == "predictions"
                else f"- Hop count in the prompt: {hop_source_record['source']} "
                f"({'injected' if guided else 'not stated - unguided arm'})"
            ),
            f"- Rows: {len(results)} of {rows_loaded_total} loaded "
            f"(per hop: {rows_loaded_per_hop}; distinct ids: {distinct_query_ids})",
            (
                f"- Evaluation set: NAMED set `{eval_set_record['named_eval_set']}` (not the "
                f"pinned 600); matches by id: {eval_set_record['matches_named_set']} "
                f"({eval_set_record['definition']['expected_total']} ids from "
                f"`{eval_set_record['definition']['source_path']}`, per hop "
                f"{eval_set_record['definition']['ids_per_hop']}); "
                f"source: {eval_set_record['rows_source']}"
                if eval_set_record.get("named_set_asserted")
                else f"- Evaluation set pinned: {eval_set_record['pinned']} "
                f"(expected {eval_set_record['expected_rows_per_hop']} rows per hop for "
                f"hops {hops}; ids checked against the pinned files: "
                f"{eval_set_record['id_identity_checked']}; "
                f"source: {eval_set_record['rows_source']})"
            ),
            (
                f"- Retrieval input: `{retrieval_path}` (sha256 `{retrieval_sha256}`)"
                if retrieval_input
                else "- Retrieval input: none (questions read from questions_template_key)"
            ),
            f"- Few-shot: enabled={few_shot_enabled} k={few_shot_k} mode={few_shot_source_mode}; "
            f"ordering: {few_shot_ordering} ({few_shot_ordering_source}); "
            + (
                f"ordering seed: {few_shot_ordering_seed} (permutation per question from "
                f"(seed, query id); {shuffle_tally['equal_to_as_is']} of "
                f"{shuffle_tally['rows_with_k_at_least_2']} rows with k >= 2 came out equal to "
                f"as_is and {shuffle_tally['equal_to_reversed']} equal to reversed; "
                f"{shuffle_tally['rows_with_k_below_2']} rows had k < 2); "
                if few_shot_ordering_seed is not None
                else ""
            )
            + f"self-examples dropped: {self_excluded_examples}",
            (
                f"- Truncation: {metrics['rows_at_max_new_tokens']} row(s) reached "
                f"max_new_tokens={metrics['max_new_tokens']}; "
                f"{metrics['rows_stopped_at_step_line_cap']} row(s) were cut off by the "
                f"step-line cap, {metrics['rows_at_step_line_cap']} row(s) have cap-many "
                "steps (see truncation_definitions in metrics.json)"
                if not args.dry_run
                else "- Truncation: unmeasured (dry run generates nothing)"
            ),
            (
                f"- Parameters: {size_record['parameter_count']:,} "
                f"(ceiling {size_record['parameter_ceiling']:,})"
                if size_record["ceiling_asserted"]
                else "- Parameter ceiling: not asserted (no model was loaded)."
            ),
            (
                f"- Cost per query: {metrics['cost']['mean_prompt_tokens_per_query']:.1f} prompt "
                f"+ {metrics['cost']['mean_completion_tokens_per_query']:.1f} completion tokens, "
                f"{metrics['cost']['mean_latency_seconds_per_query']:.3f}s "
                f"(means over {metrics['cost']['rows_measured']} rows)"
                if metrics["cost"]["rows_measured"]
                else "- Cost per query: unmeasured (nothing was generated in this run)."
            ),
            f"- Predictions: `{output_dir / 'results.json'}`",
        ],
    )
    print(f"\nResults saved to: {output_dir}")

    # Deferred to here on purpose (see where anchor_count_mismatch is computed): everything
    # this run produced - results.json, the config snapshot, metrics.json with the two
    # counts in it, the run note - is already on disk, so refusing now costs a reader
    # nothing and costs a GPU run nothing. The non-zero exit is still a refusal: the anchor
    # coverage of this run may not be trusted, and no sheet should be rendered from it
    # until the cause is found.
    if anchor_count_mismatch:
        raise SystemExit(
            f"[decomposer] wrote {anchor_prompts_logged} anchor prompt file(s) but "
            f"{len(anchor_ids_in_rows)} of the {len(anchor_ids)} anchor ids are among this "
            "run's rows. Anchor prompts are named by query id, so this means two rows share "
            "an id or an id could not be turned into a file name. The run's outputs are "
            f"complete and were written to {output_dir} (metrics.json records "
            f"anchor_prompts_logged={anchor_prompts_logged} against "
            f"anchor_prompts_expected={len(anchor_ids_in_rows)}); it is the ANCHOR COVERAGE "
            "that is not to be trusted, not the generations."
        )


if __name__ == "__main__":
    main()
