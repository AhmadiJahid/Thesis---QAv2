#!/usr/bin/env python3
"""exp-050 (ADR 0056): build R2 = exp-046's relation classifier R with its training lines doubled by
their MetaQA NTM versions. TRAIN data only; needs torch (contabo venv).

    python scripts/exp050_build_r2.py [--config exp050_r2_build.json] [--run-dir runs/exp-050/train]

Recipe (one change from exp-046, ADR 0052 items 4 and 6):

1. The vanilla rows are rebuilt with exp-046's own code and config (``build_label_rows``: KB-derived
   labels, eval250 text dedup, ``random.Random(42)`` 10% held-out split by line). Their jsonl must hash to
   exp-046's recorded ``labels_sha256`` and a head retrained from them must equal exp-046's frozen head
   (classes, coefficients, intercepts): the recipe is reproduced before it is changed.
2. The 1-hop NTM train file (sha256-pinned) must be line-aligned with the vanilla one: same non-empty line
   count; on every line exactly one bracketed entity equal to the vanilla topic and the same answer field.
3. A line is dropped (both wordings) when its vanilla OR its NTM text equals a question of vanilla eval250
   or of the exp-048 NTM 750 (the eval-text dedup extended to the new wording).
4. Each remaining vanilla row gets an NTM row: the NTM question, the vanilla line's labels and split, and
   the vanilla wording pattern as its group key. R2's head is trained by exp-046's ``training_pairs`` /
   ``train_head`` on vanilla + NTM build-split rows (unique masked texts weighted by line count; a line whose
   NTM text equals its vanilla text therefore counts twice). Encoder, masking, C, max_iter, seed: exp-046's.
   ``entity_choice`` is copied from R's frozen config, not re-chosen.

Measured on the held-out train slice (descriptive): R and R2 gold-mask accuracy and end-to-end accuracy
(the fallback exactly as the compiler calls it) on vanilla-held-out and NTM-held-out lines; and a
5-fold grouped-by-vanilla-pattern check where both R-fold and R2-fold are trained without the fold's
patterns, measured on the fold's vanilla and NTM lines (NTM paraphrases of wordings never trained on).
Also counted: how many exp-048 NTM 1-hop eval questions have a wording (topic masked) that occurs among the
NTM train wordings - the in-distribution threat of ADR 0056.

Outputs: runs/exp-050/train/{labels_vanilla,rows_r2}.jsonl (gitignored), the R2 head (one line, no newline),
its classifier config (sha256 pin) and experiments/exp-050/train_build_summary.json (counts only).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp046_build_step_models import (  # noqa: E402
    _Encoded, build_label_rows, eval_classifier_gold_mask, eval_end_to_end, eval_questions, parse_train_line,
    training_pairs, train_head, unbracket,
)
from metaqa_step_fallback import sha256_file  # noqa: E402
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path  # noqa: E402
from seeding import set_global_seed  # noqa: E402


def nonempty_lines(p: Path) -> List[str]:
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def check_alignment(van: Sequence[str], ntm: Sequence[str]) -> Dict[str, int]:
    """Refuse unless the NTM lines are the vanilla lines reworded: same count, one bracketed entity equal to
    the vanilla topic, the same answer field. Returns counts."""
    if len(van) != len(ntm):
        raise SystemExit(f"alignment: {len(van)} vanilla vs {len(ntm)} NTM non-empty lines")
    same_text = 0
    for i, (v, n) in enumerate(zip(van, ntm)):
        pv, pn = parse_train_line(v), parse_train_line(n)
        if pv is None or pn is None:
            raise SystemExit(f"alignment: line {i} malformed (vanilla {pv is None}, NTM {pn is None})")
        if pv[1] != pn[1]:
            raise SystemExit(f"alignment: line {i} topic differs")
        if v.split("\t", 1)[1].strip() != n.split("\t", 1)[1].strip():
            raise SystemExit(f"alignment: line {i} answer field differs")
        same_text += " ".join(unbracket(pv[0]).lower().split()) == " ".join(unbracket(pn[0]).lower().split())
    return {"lines": len(van), "ntm_text_equal_vanilla_normalised": same_text}


def extended_drop(van: Sequence[str], ntm: Sequence[str], eval_qs: Set[str]) -> Set[int]:
    """Line indices whose vanilla or NTM text (brackets removed, case-folded) equals an eval question."""
    out = set()
    for i, (v, n) in enumerate(zip(van, ntm)):
        if any(unbracket(x.split("\t", 1)[0]).strip().lower() in eval_qs for x in (v, n)):
            out.add(i)
    return out


def r2_rows(van_rows: Sequence[dict], ntm: Sequence[str], drop: Set[int]) -> List[dict]:
    """exp-046's vanilla rows minus ``drop``, each followed by its NTM row (same labels, split, group key)."""
    out = []
    for r in van_rows:
        if r["idx"] in drop:
            continue
        q = parse_train_line(ntm[r["idx"]])[0]
        out.append({**r, "wording": "vanilla"})
        out.append({**r, "question": q, "wording": "ntm"})
    return out


def head_equal(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    same_classes = list(a["classes"]) == list(b["classes"])
    if not same_classes:
        return {"classes_equal": False, "exact": False}
    dc = float(np.max(np.abs(np.asarray(a["coef"]) - np.asarray(b["coef"]))))
    di = float(np.max(np.abs(np.asarray(a["intercept"]) - np.asarray(b["intercept"]))))
    return {"classes_equal": True, "exact": a["coef"] == b["coef"] and a["intercept"] == b["intercept"],
            "max_abs_diff_coef": dc, "max_abs_diff_intercept": di}


def subset(rows: Sequence[dict], wording: str) -> List[dict]:
    return [r for r in rows if r.get("wording", "vanilla") == wording]


def ntm_eval_wording_overlap(paths_cfg: dict, data_root: Path, manifest_rel: str, ntm_train: Sequence[str],
                             van_train: Sequence[str]) -> Dict[str, Any]:
    """1-hop: how many exp-048 NTM eval questions have a masked wording among the NTM / vanilla train
    wordings (question text only; no answer, no decode)."""
    from exp048_wording_strata import wording

    man = json.loads((_REPO_ROOT / manifest_rel).read_text(encoding="utf-8"))
    hm = man["hops"]["1"]
    ntm_dir = resolve_path(require(paths_cfg, "datasets.metaqa_ntm_dir"), data_root)
    test = [ln for ln in (ntm_dir / hm["paraphrase_file"]).read_bytes().decode("utf-8").splitlines() if ln.strip()]
    w_ntm = {wording(ln.split("\t")[0]) for ln in ntm_train}
    w_van = {wording(ln.split("\t")[0]) for ln in van_train}
    items = [wording(test[i].split("\t")[0]) for i in hm["line_indices_0based"]]
    return {"hop": 1, "items": len(items), "ntm_train_wordings": len(w_ntm), "vanilla_train_wordings": len(w_van),
            "eval_items_wording_in_ntm_train": sum(w in w_ntm for w in items),
            "eval_items_wording_in_vanilla_train": sum(w in w_van for w in items),
            "eval_items_wording_in_either": sum(w in w_ntm or w in w_van for w in items),
            "_definition": "wording = question with its bracketed topic masked as [E], lower-cased, whitespace "
                           "folded (scripts/exp048_wording_strata.py). Question level; R acts on decomposition steps."}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="exp050_r2_build.json")
    ap.add_argument("--run-dir", type=Path, default=Path("runs/exp-050/train"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    base = load_config(require(cfg, "base_config"))
    r_cfg = load_config(require(cfg, "r_classifier_config"))
    r_summary = json.loads((_REPO_ROOT / require(cfg, "r_build_summary")).read_text(encoding="utf-8"))
    paths_cfg = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths_cfg["data_root_resolved"])
    seed = int(require(cfg, "seed"))
    if seed != int(require(base, "seed")):
        raise SystemExit("seed differs from exp-046's build config")
    set_global_seed(seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    from kg import build_metaqa_kg

    kb_path = resolve_path(require(paths_cfg, "datasets." + require(base, "kb_key")), data_root)
    kg = build_metaqa_kg(kb_path)
    van_path = resolve_path(require(base, "train_file"), data_root)
    ntm_spec = require(cfg, "ntm_train")
    ntm_path = resolve_path(require(ntm_spec, "file"), data_root)
    for p, want in ((van_path, require(cfg, "vanilla_train_sha256")), (ntm_path, require(ntm_spec, "sha256"))):
        if sha256_file(p) != want:
            raise SystemExit(f"{p}: sha256 != pinned {want}")
    van, ntm = nonempty_lines(van_path), nonempty_lines(ntm_path)
    if len(ntm) != int(require(ntm_spec, "lines")):
        raise SystemExit(f"{ntm_path}: {len(ntm)} lines != pinned {ntm_spec['lines']}")
    align = check_alignment(van, ntm)
    print("alignment", align)

    # 1. exp-046's vanilla rows, exactly (labels jsonl sha256 = exp-046's)
    eval_qs_r = eval_questions(paths_cfg, data_root, require(base, "exclude_eval_question_keys"),
                               require(base, "exclude_eval_hops"))
    van_rows, van_stats = build_label_rows(kg, van, eval_qs_r, seed, float(require(base, "heldout_fraction")))
    lab_path = args.run_dir / "labels_vanilla.jsonl"
    with lab_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in van_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lab_sha = sha256_file(lab_path)
    labels_reproduced = lab_sha == r_summary["labels"]["labels_sha256"]
    if not labels_reproduced:
        raise SystemExit(f"vanilla labels sha256 {lab_sha} != exp-046's {r_summary['labels']['labels_sha256']}")

    # 3./4. extended dedup and the doubled rows
    eval_qs = eval_questions(paths_cfg, data_root, require(cfg, "exclude_eval_question_keys"),
                             require(cfg, "exclude_eval_hops"))
    drop_all = extended_drop(van, ntm, eval_qs)
    kept_idx = {r["idx"] for r in van_rows}
    drop = drop_all & kept_idx
    rows = r2_rows(van_rows, ntm, drop)
    rows_path = args.run_dir / "rows_r2.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from metaqa_step_fallback import E5Encoder, RelationClassifier, StepFallback
    from model_size import assert_within_ceiling, load_limits
    from evaluate_decompositions import StepOp, build_reverse_index, movie_id, value_entity_id

    rc = require(base, "classifier")
    masking = load_config(require(rc, "masking_config"))
    placeholders = {"fwd": require(masking, "movie_placeholder"), "rev": require(masking, "person_placeholder")}
    encoder_spec = dict(require(rc, "encoder"))
    raw = E5Encoder(encoder_spec)
    size = assert_within_ceiling(raw.model, component="retrieval", model_id=encoder_spec["model_id"], limits=load_limits())
    enc = _Encoded(raw)
    C, max_iter = float(require(rc, "logreg_C")), int(require(rc, "logreg_max_iter"))

    # 1b. R's head reproduced from the vanilla rows
    tx, ty, tw = training_pairs(van_rows, placeholders)
    head_r_rebuilt = train_head(enc.encode(tx), ty, tw, C, max_iter, seed)
    head_r_path = _REPO_ROOT / require(r_cfg, "head_path")
    if sha256_file(head_r_path) != require(r_cfg, "head_sha256"):
        raise SystemExit("exp-046 R head file differs from its pin")
    head_r = json.loads(head_r_path.read_text(encoding="utf-8"))
    repro = head_equal(head_r_rebuilt, head_r)
    print("R reproduced", repro)
    tol = float(require(cfg, "recipe_reproduction_tolerance"))
    repro["tolerance"] = tol
    if not repro["classes_equal"] or max(repro["max_abs_diff_coef"], repro["max_abs_diff_intercept"]) > tol:
        raise SystemExit(f"exp-046's R head does not reproduce from its recipe: {repro}")

    # 4. R2
    tx2, ty2, tw2 = training_pairs(rows, placeholders)
    head2 = train_head(enc.encode(tx2), ty2, tw2, C, max_iter, seed)
    version = require(cfg, "version")
    rows_sha = sha256_file(rows_path)
    head_doc = {"_note": "exp-050 (ADR 0056) R2: exp-046's linear soft-max head recipe over frozen e5-small-v2, trained on "
                         "masked MetaQA train 1-hop questions in their vanilla AND NTM wording (build split, unambiguous "
                         "KB-derived labels, NTM rows labelled by line alignment). FROZEN: its sha256 is pinned in "
                         "configs/metaqa_relation_classifier_exp050.json.",
                "version": version, "encoder": encoder_spec, "placeholders": placeholders,
                "train": {"unique_texts": len(tx2), "lines": int(tw2.sum()), "C": C, "max_iter": max_iter, "seed": seed,
                          "rows_sha256": rows_sha, "vanilla_labels_sha256": lab_sha},
                **head2}
    head_out = _REPO_ROOT / require(cfg, "head_out")
    head_out.parent.mkdir(parents=True, exist_ok=True)
    head_out.write_text(json.dumps(head_doc), encoding="utf-8")  # one line, no newline: same sha256 on any checkout
    head_sha = sha256_file(head_out)
    r2_cfg_doc = {
        "_note": "exp-050 (ADR 0056) R2: exp-046's relation classifier fallback with the head retrained on vanilla + NTM "
                 "train 1-hop questions. Read only when a kg-eval config names it (relation_classifier_config, "
                 "configs/metaqa_kg_eval_r2.json). head_sha256 is the freeze. min_entity_len, max_candidates and "
                 "entity_choice are copied from exp-046's frozen R config.",
        "version": version, "head_path": require(cfg, "head_out"), "head_sha256": head_sha,
        "min_entity_len": r_cfg["min_entity_len"], "max_candidates": r_cfg["max_candidates"],
        "entity_choice": r_cfg["entity_choice"],
    }
    (_REPO_ROOT / require(cfg, "config_out")).write_text(json.dumps(r2_cfg_doc, indent=1) + "\n", encoding="utf-8",
                                                         newline="\n")

    # measurements on the held-out slice: R (frozen file) and R2, vanilla and NTM wording
    def lookups(fb: StepFallback) -> None:
        fb.bind(kg, build_reverse_index(kg),
                movie_lookup=lambda n, rel: movie_id(kg, StepOp(op="VALUES_OF_MOVIE", relation=rel, movie=n)),
                value_lookup=lambda n, rel: value_entity_id(kg, StepOp(op="MOVIES_WITH_VALUE", relation=rel, entity=n)))

    heads = {"R": (r_cfg, head_r), "R2": (r2_cfg_doc, head_doc)}
    heldout: Dict[str, Dict[str, Any]] = {}
    for name, (c, h) in heads.items():
        heldout[name] = {}
        for w in ("vanilla", "ntm"):
            sub = subset(rows, w)
            fb = StepFallback(None, RelationClassifier(c, encoder=enc))
            lookups(fb)
            heldout[name][w] = {"gold_mask": eval_classifier_gold_mask(h, enc, sub, placeholders),
                                "end_to_end": eval_end_to_end(fb, sub, use_templates=False)}
            print(name, w, json.dumps({k: v.get("accuracy", v.get("accuracy_on_all_labelled"))
                                       for k, v in heldout[name][w].items()}))

    # grouped by vanilla wording pattern: R-fold and R2-fold never see the fold's patterns
    pats = sorted({r["pattern"] for r in van_rows if r["split"] == "build" and len(r["labels"]) == 1})
    order = pats[:]
    random.Random(seed).shuffle(order)
    k = int(require(rc, "group_folds"))
    folds = [set(order[i::k]) for i in range(k)]
    grouped: Dict[str, Any] = {"R": {"vanilla": [], "ntm": []}, "R2": {"vanilla": [], "ntm": []}}
    build_kept = [r for r in rows if r["split"] == "build"]
    for i, fold in enumerate(folds):
        train_pats = set(pats) - fold
        hx, hy, hw = training_pairs(subset(rows, "vanilla"), placeholders, patterns=train_pats)
        h_r = train_head(enc.encode(hx), hy, hw, C, max_iter, seed)
        hx2, hy2, hw2 = training_pairs(rows, placeholders, patterns=train_pats)
        h_r2 = train_head(enc.encode(hx2), hy2, hw2, C, max_iter, seed)
        for w in ("vanilla", "ntm"):
            fake = [{**r, "split": "fold"} for r in subset(build_kept, w) if r["pattern"] in fold and r["labels"]]
            for name, h in (("R", h_r), ("R2", h_r2)):
                res = eval_classifier_gold_mask(h, enc, fake, placeholders, split="fold")
                grouped[name][w].append({"fold": i, "patterns": len(fold), **res})
    for name in grouped:
        for w in ("vanilla", "ntm"):
            fr = grouped[name][w]
            n = sum(f["n"] for f in fr)
            grouped[name][w] = {"folds": fr, "n": n, "correct": sum(f.get("correct", 0) for f in fr),
                                "accuracy": sum(f.get("correct", 0) for f in fr) / n if n else None}
    print("grouped", {n: {w: grouped[n][w]["accuracy"] for w in grouped[n]} for n in grouped})

    by_wording = Counter((r["wording"], r["split"], len(r["labels"]) == 1) for r in rows)
    summary = {
        "created_utc": now_iso(), "config": args.config, "version": version,
        "inputs": {"vanilla_train_file": str(require(base, "train_file")), "vanilla_train_sha256": sha256_file(van_path),
                   "ntm_train_file": str(require(ntm_spec, "file")), "ntm_train_sha256": sha256_file(ntm_path),
                   "kb_sha256": sha256_file(kb_path)},
        "alignment": align,
        "recipe_reproduced": {"vanilla_labels_sha256": lab_sha, "equals_exp046_labels_sha256": labels_reproduced,
                              "vanilla_label_stats": van_stats, "r_head_retrained_vs_frozen": repro,
                              "r_head_sha256": require(r_cfg, "head_sha256")},
        "dedup": {"eval_question_keys": require(cfg, "exclude_eval_question_keys"),
                  "eval_questions_read_for_exclusion": len(eval_qs),
                  "lines_matching_any_eval_question": len(drop_all),
                  "extra_lines_dropped_vs_exp046": len(drop),
                  "_rule": "a line is dropped (both wordings) when its vanilla or NTM text (brackets removed, case-folded) "
                           "equals a vanilla eval250 or exp-048 NTM question; exp-046's vanilla-only drops come first"},
        "rows": {"total": len(rows), "rows_sha256": rows_sha,
                 "by_wording_split_unambiguous": {f"{w}|{s}|{'unamb' if u else 'other'}": c
                                                  for (w, s, u), c in sorted(by_wording.items())}},
        "r_train": {"unique_texts": len(tx), "lines": int(tw.sum())},
        "r2_train": {"unique_texts": len(tx2), "lines": int(tw2.sum()), "classes": head2["classes"]},
        "head_out": require(cfg, "head_out"), "head_sha256": head_sha, "config_out": require(cfg, "config_out"),
        "entity_choice": r_cfg["entity_choice"], "model_size": size,
        "heldout": heldout,
        "grouped_by_vanilla_pattern_gold_mask": grouped,
        "threat_ntm_eval_wording_overlap": ntm_eval_wording_overlap(paths_cfg, data_root,
                                                                    require(cfg, "ntm_eval_manifest"), ntm, van),
    }
    out = _REPO_ROOT / require(cfg, "summary_out")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: summary[k] for k in ("head_sha256", "dedup", "r2_train", "threat_ntm_eval_wording_overlap")},
                     indent=1))


if __name__ == "__main__":
    main()
