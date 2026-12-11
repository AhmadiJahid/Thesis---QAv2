#!/usr/bin/env python3
"""exp-046 (ADR 0052): build T (step templates) and R (relation classifier) from MetaQA TRAIN only.

    python scripts/exp046_build_step_models.py labels      # KB-derived labels + build/held-out split
    python scripts/exp046_build_step_models.py templates   # T from the build split, measured on held-out
    python scripts/exp046_build_step_models.py classifier  # R (needs torch): head + held-out accuracy
    python scripts/exp046_build_step_models.py all

Labels. Every MetaQA 1-hop train line is "question with [topic]<TAB>answer|answer". With the gold-path
logic of ``scripts/metaqa_gold_path_check.py`` (``PathOracle.matches``, exactly one edge, both
directions, the ``keep_topic`` convention a 1-hop answer follows), the (relation, direction) edges
from the topic whose image equals the gold answer set are the line's label set. A line with exactly
one such edge is unambiguous; ambiguous lines (e.g. the director also wrote every film) and lines with
none (same-title films merged in kb.txt) are kept for coverage counts but never train anything.

Leakage guard. The eval-set question files are read only to drop any train line whose text (brackets
removed) equals an eval question, case-insensitively; the count is reported. No eval answer, topic,
decomposition or decode is opened here.

Outputs: runs/exp-046/train/labels.jsonl (train rows, gitignored), the frozen T config, the R head and
its config, and experiments/exp-046/train_build_summary.json (counts and held-out measurements only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_decompositions import StepOp, build_reverse_index, movie_id, value_entity_id  # noqa: E402
from kg import MetaQAKG, build_metaqa_kg  # noqa: E402
from metaqa_gold_path_check import PathOracle  # noqa: E402
from metaqa_step_fallback import (  # noqa: E402
    SLOT, LinearHead, RelationClassifier, StepFallback, StepTemplates, label_str, norm_step, sha256_file,
    split_movie_prefix,
)
from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path  # noqa: E402
from seeding import set_global_seed  # noqa: E402

BRACKET_RX = re.compile(r"\[([^\]]+)\]")


# ------------------------------------------------------------------ labels


def parse_train_line(line: str) -> Optional[Tuple[str, str, List[str]]]:
    """(question with brackets, topic, answers) or None for a malformed line."""
    if "\t" not in line:
        return None
    q, a = line.split("\t", 1)
    m = BRACKET_RX.search(q)
    if not m or len(BRACKET_RX.findall(q)) != 1:
        return None
    return q.strip(), m.group(1), [x.strip() for x in a.split("|") if x.strip()]


def unbracket(q: str) -> str:
    return BRACKET_RX.sub(lambda m: m.group(1), q)


def pattern_of(q: str) -> str:
    """The masked wording pattern: the bracketed topic -> [E], lower-cased, whitespace collapsed."""
    return re.sub(r"\s+", " ", BRACKET_RX.sub("\x00", q)).strip().lower().replace("\x00", SLOT)


def derive_labels(kg: MetaQAKG, oracle: PathOracle, topic: str, answers: Sequence[str]) -> Optional[List[str]]:
    """Sorted (relation:direction) labels whose 1-edge image from ``topic`` equals the gold set
    (keep_topic), [] when none does, None when the topic or an answer is not a KB entity."""
    if topic not in kg.entity_to_id or any(a not in kg.entity_to_id for a in answers):
        return None
    gold = {kg.entity_to_id[a] for a in answers}
    hits = oracle.matches(kg.entity_to_id[topic], 1, gold)["keep_topic"]
    return sorted({label_str(rel, d) for ((rel, d),) in hits})


def eval_questions(paths_cfg: dict, data_root: Path, keys: Sequence[str], hops: Sequence[int]) -> Set[str]:
    out: Set[str] = set()
    for key in keys:
        for h in hops:
            f = resolve_path(require(paths_cfg, "datasets." + key).format(hop=h), data_root)
            out |= {ln.strip().lower() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()}
    return out


def build_label_rows(kg: MetaQAKG, lines: Sequence[str], eval_qs: Set[str], seed: int,
                     heldout_fraction: float) -> Tuple[List[dict], dict]:
    oracle = PathOracle(kg)
    n = len(lines)
    heldout = set(random.Random(seed).sample(range(n), int(round(heldout_fraction * n))))
    rows, stats = [], Counter()
    for i, ln in enumerate(lines):
        parsed = parse_train_line(ln)
        if parsed is None:
            stats["malformed"] += 1
            continue
        q, topic, answers = parsed
        if unbracket(q).strip().lower() in eval_qs:
            stats["excluded_equal_to_eval_question"] += 1
            continue
        labels = derive_labels(kg, oracle, topic, answers)
        if labels is None:
            stats["entity_not_in_kb"] += 1
            labels = []
        stats[f"labels_{min(len(labels), 2)}{'+' if len(labels) >= 2 else ''}"] += 1
        rows.append({"idx": i, "question": q, "topic": topic, "pattern": pattern_of(q), "labels": labels,
                     "split": "heldout" if i in heldout else "build"})
    stats["rows"] = len(rows)
    stats["build"] = sum(r["split"] == "build" for r in rows)
    stats["heldout"] = sum(r["split"] == "heldout" for r in rows)
    return rows, dict(stats)


# ------------------------------------------------------------------ T


def build_templates(rows: Sequence[dict], min_support: int, min_purity: float) -> Tuple[List[dict], dict]:
    by_pat: Dict[str, Counter] = defaultdict(Counter)
    total_by_pat: Counter = Counter()
    for r in rows:
        if r["split"] != "build":
            continue
        total_by_pat[r["pattern"]] += 1
        if len(r["labels"]) == 1:
            by_pat[r["pattern"]][r["labels"][0]] += 1
    templates, dropped = [], []
    for pat in sorted(total_by_pat):
        c = by_pat.get(pat, Counter())
        support = sum(c.values())
        if not support:
            dropped.append({"pattern": pat, "reason": "no unambiguous label", "lines": total_by_pat[pat]})
            continue
        (lab, top), = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:1]
        purity = top / support
        if support < min_support or purity < min_purity:
            dropped.append({"pattern": pat, "reason": f"support {support} / purity {purity:.3f}", "label": lab})
            continue
        rel, d = lab.rsplit(":", 1)
        templates.append({"pattern": pat, "relation": rel, "direction": d, "support": support,
                          "purity": round(purity, 4)})
    return templates, {"patterns_in_build_split": len(total_by_pat), "templates": len(templates),
                       "dropped": dropped}


def step_text(row: dict) -> str:
    """A held-out train question as a step: brackets removed, the compiler's normal form."""
    return norm_step(unbracket(row["question"]))


def entity_ok(direction: str, entity: str, topic: str) -> bool:
    """The entity resolves to the topic under the executor's exact lookup (which also tries the
    name with a trailing "?" restored); for a movie, the stripped or unstripped name."""
    names = split_movie_prefix(entity) if direction == "fwd" else (entity, None)
    return any(n is not None and topic in (n, n + "?") for n in names)


def eval_templates(t: StepTemplates, rows: Sequence[dict]) -> dict:
    held = [r for r in rows if r["split"] == "heldout"]
    matched = correct = labelled = labelled_matched = 0
    for r in held:
        m = t.match(step_text(r))
        if r["labels"]:
            labelled += 1
        if m is None:
            continue
        matched += 1
        if r["labels"]:
            labelled_matched += 1
            if label_str(m["relation"], m["direction"]) in r["labels"] and entity_ok(m["direction"], m["entity"], r["topic"]):
                correct += 1
    return {"heldout_lines": len(held), "matched": matched, "coverage": matched / len(held) if held else None,
            "labelled_lines": labelled, "labelled_matched": labelled_matched, "correct": correct,
            "accuracy_on_matched_labelled": correct / labelled_matched if labelled_matched else None,
            "accuracy_on_all_labelled": correct / labelled if labelled else None,
            "_definition": "matched = the whole step fits a template; correct = template label is in the line's "
                           "KB-derived label set AND the captured entity (movie prefix handled as the compiler does) "
                           "is the bracketed topic"}


# ------------------------------------------------------------------ R


def masked_text(row: dict, direction: str, placeholders: Dict[str, str]) -> str:
    return norm_step(BRACKET_RX.sub(lambda m: placeholders[direction], row["question"]))


def train_head(X: np.ndarray, y: List[str], w: np.ndarray, C: float, max_iter: int, seed: int) -> Dict[str, Any]:
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
    clf.fit(X, y, sample_weight=w)
    return {"classes": [str(c) for c in clf.classes_], "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()}


def training_pairs(rows: Sequence[dict], placeholders: Dict[str, str], split: str = "build",
                   patterns: Optional[Set[str]] = None) -> Tuple[List[str], List[str], np.ndarray]:
    """Unique (masked text, label) pairs of the unambiguous rows, weighted by their line count."""
    cnt: Counter = Counter()
    for r in rows:
        if r["split"] != split or len(r["labels"]) != 1:
            continue
        if patterns is not None and r["pattern"] not in patterns:
            continue
        lab = r["labels"][0]
        cnt[(masked_text(r, lab.rsplit(":", 1)[1], placeholders), lab)] += 1
    keys = sorted(cnt)
    return [k[0] for k in keys], [k[1] for k in keys], np.array([cnt[k] for k in keys], dtype=np.float64)


class _Encoded:
    """Encoder wrapper with a text cache, so each distinct string is embedded once."""

    def __init__(self, enc: Any) -> None:
        self.enc, self.cache = enc, {}
        self.model = getattr(enc, "model", None)
        self.parameter_count = getattr(enc, "parameter_count", None)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.enc.encode(todo)):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])


def eval_classifier_gold_mask(head: Dict[str, Any], enc: _Encoded, rows: Sequence[dict], placeholders: Dict[str, str],
                              split: str = "heldout") -> dict:
    """R alone: the gold topic masked (placeholder from the label's direction), label in the label set?"""
    held = [r for r in rows if r["split"] == split and r["labels"]]
    lh = LinearHead(head)
    texts, sets = [], []
    for r in held:
        d = r["labels"][0].rsplit(":", 1)[1]  # every label of a line has the same direction (bipartite KB)
        texts.append(masked_text(r, d, placeholders))
        sets.append(set(r["labels"]))
    if not texts:
        return {"n": 0}
    pred = [lh.classes[i] for i in lh.proba(enc.encode(texts)).argmax(axis=1)]
    ok = [p in s for p, s in zip(pred, sets)]
    unamb = [o for o, r in zip(ok, held) if len(r["labels"]) == 1]
    return {"n": len(held), "correct": int(sum(ok)), "accuracy": float(np.mean(ok)),
            "n_unambiguous": len(unamb), "accuracy_unambiguous": float(np.mean(unamb)) if unamb else None}


def eval_end_to_end(fallback: StepFallback, rows: Sequence[dict], use_templates: bool) -> dict:
    """The fallback exactly as the compiler calls it, on held-out train questions as steps:
    answered / correct (label in the label set and entity = the topic)."""
    held = [r for r in rows if r["split"] == "heldout"]
    if fallback.classifier is not None:  # batch-embed every text R will score
        texts = []
        for r in held:
            if not (use_templates and fallback.templates.match(step_text(r))):
                texts += fallback.candidate_texts(step_text(r))
        fallback.classifier.prefetch(texts)
    answered = correct = labelled = 0
    by_source: Counter = Counter()
    for r in held:
        labelled += bool(r["labels"])
        fallback.start_item()
        rec = fallback.named_step(step_text(r))
        fallback.end_item(compiled=rec is not None)
        if rec is None:
            continue
        answered += 1
        by_source[rec["source"]] += 1
        if r["labels"] and label_str(rec["relation"], rec["direction"]) in r["labels"] \
                and entity_ok(rec["direction"], rec["entity"], r["topic"]):
            correct += 1
    return {"heldout_lines": len(held), "answered": answered, "answered_by_source": dict(by_source),
            "labelled_lines": labelled, "correct": correct,
            "accuracy_on_all_labelled": correct / labelled if labelled else None,
            "templates_first": use_templates}


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["labels", "templates", "classifier", "all"])
    ap.add_argument("--config", default="exp046_step_models.json")
    ap.add_argument("--run-dir", type=Path, default=Path("runs/exp-046/train"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths_cfg = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths_cfg["data_root_resolved"])
    seed = int(require(cfg, "seed"))
    set_global_seed(seed)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    labels_path = run_dir / "labels.jsonl"
    summary_path = _REPO_ROOT / require(cfg, "summary_out")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    kb_path = resolve_path(require(paths_cfg, "datasets." + require(cfg, "kb_key")), data_root)
    kg = build_metaqa_kg(kb_path)
    steps = ["labels", "templates", "classifier"] if args.step == "all" else [args.step]

    if "labels" in steps:
        train_path = resolve_path(require(cfg, "train_file"), data_root)
        lines = [ln for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_qs = eval_questions(paths_cfg, data_root, require(cfg, "exclude_eval_question_keys"),
                                 require(cfg, "exclude_eval_hops"))
        rows, stats = build_label_rows(kg, lines, eval_qs, seed, float(require(cfg, "heldout_fraction")))
        with labels_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lab_counts = Counter(r["labels"][0] for r in rows if len(r["labels"]) == 1 and r["split"] == "build")
        summary["labels"] = {
            "created_utc": now_iso(), "train_file": str(require(cfg, "train_file")),
            "train_file_sha256": sha256_file(train_path), "kb_sha256": sha256_file(kb_path),
            "train_lines": len(lines), "eval_questions_read_for_exclusion": len(eval_qs), **stats,
            "build_unambiguous_by_label": dict(sorted(lab_counts.items())),
            "labels_sha256": sha256_file(labels_path),
            "_method": "PathOracle.matches(topic, 1, gold)['keep_topic'] (scripts/metaqa_gold_path_check.py); "
                       "labels_1 = unambiguous (trains T and R), labels_2+ = ambiguous, labels_0 = no 1-edge path",
        }
        print(json.dumps(summary["labels"], indent=1))

    rows = [json.loads(ln) for ln in labels_path.read_text(encoding="utf-8").splitlines()]

    if "templates" in steps:
        tc = require(cfg, "templates")
        templates, info = build_templates(rows, int(require(tc, "min_support")), float(require(tc, "min_purity")))
        t_cfg = {
            "_note": "exp-046 (ADR 0052) T: step templates derived ONLY from MetaQA train 1-hop questions "
                     "(build split; scripts/exp046_build_step_models.py templates). Each pattern is a train "
                     "question wording with its bracketed topic masked as [E]; relation/direction = the majority "
                     "KB-derived label of its unambiguous build-split lines. FROZEN at the commit that adds it, "
                     "before any evaluation on the 750 eval questions. Read only when a kg-eval config names it "
                     "(step_templates_config).",
            "version": "exp046-t-v1",
            "source": {"train_file": require(cfg, "train_file"), "labels_sha256": summary["labels"]["labels_sha256"],
                       "min_support": tc["min_support"], "min_purity": tc["min_purity"], "seed": seed},
            "templates": templates,
        }
        out = _REPO_ROOT / require(tc, "out")
        out.write_text(json.dumps(t_cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        ev = eval_templates(StepTemplates(t_cfg), rows)
        summary["templates"] = {"created_utc": now_iso(), "out": require(tc, "out"), "sha256": sha256_file(out),
                                **{k: v for k, v in info.items()}, "heldout": ev}
        print(json.dumps({k: v for k, v in summary["templates"].items() if k != "dropped"}, indent=1))

    if "classifier" in steps:
        from metaqa_step_fallback import E5Encoder
        from model_size import assert_within_ceiling, load_limits

        rc = require(cfg, "classifier")
        masking = load_config(require(rc, "masking_config"))
        placeholders = {"fwd": require(masking, "movie_placeholder"), "rev": require(masking, "person_placeholder")}
        encoder_spec = dict(require(rc, "encoder"))
        raw = E5Encoder(encoder_spec)
        size = assert_within_ceiling(raw.model, component="retrieval", model_id=encoder_spec["model_id"], limits=load_limits())
        enc = _Encoded(raw)
        C, max_iter = float(require(rc, "logreg_C")), int(require(rc, "logreg_max_iter"))

        # group k-fold by wording pattern on the build split: accuracy on patterns never trained on
        pats = sorted({r["pattern"] for r in rows if r["split"] == "build" and len(r["labels"]) == 1})
        order = pats[:]
        random.Random(seed).shuffle(order)
        k = int(require(rc, "group_folds"))
        folds = [set(order[i::k]) for i in range(k)]
        fold_res = []
        for i, fold in enumerate(folds):
            tx, ty, tw = training_pairs(rows, placeholders, patterns=set(pats) - fold)
            head_i = train_head(enc.encode(tx), ty, tw, C, max_iter, seed)
            fake = [{**r, "split": "fold"} for r in rows if r["split"] == "build" and r["pattern"] in fold and r["labels"]]
            res = eval_classifier_gold_mask(head_i, enc, fake, placeholders, split="fold")
            fold_res.append({"fold": i, "patterns": len(fold), **res})
        tot_n = sum(f["n"] for f in fold_res)
        group_cv = {"folds": fold_res, "n": tot_n,
                    "accuracy": sum(f["correct"] for f in fold_res) / tot_n if tot_n else None}

        tx, ty, tw = training_pairs(rows, placeholders)
        head = train_head(enc.encode(tx), ty, tw, C, max_iter, seed)
        head_doc = {"_note": "exp-046 (ADR 0052) R: linear soft-max head over frozen e5-small-v2 embeddings of masked "
                             "MetaQA train 1-hop questions (build split, unambiguous KB-derived labels). FROZEN: its "
                             "sha256 is pinned in configs/metaqa_relation_classifier_exp046.json.",
                    "version": "exp046-r-v1", "encoder": encoder_spec, "placeholders": placeholders,
                    "train": {"unique_texts": len(tx), "lines": int(tw.sum()), "C": C, "max_iter": max_iter, "seed": seed,
                              "labels_sha256": summary["labels"]["labels_sha256"]},
                    **head}
        head_out = _REPO_ROOT / require(rc, "head_out")
        head_out.parent.mkdir(parents=True, exist_ok=True)
        head_out.write_text(json.dumps(head_doc), encoding="utf-8")  # one line, no newline: the sha256 is the same on any checkout
        head_sha = sha256_file(head_out)
        gold_mask = eval_classifier_gold_mask(head_doc, enc, rows, placeholders)

        # end to end (entity matcher + admissibility + head), each entity choice, R alone and T then R
        def lookups(fb: StepFallback) -> None:
            fb.bind(kg, build_reverse_index(kg),
                    movie_lookup=lambda n, rel: movie_id(kg, StepOp(op="VALUES_OF_MOVIE", relation=rel, movie=n)),
                    value_lookup=lambda n, rel: value_entity_id(kg, StepOp(op="MOVIES_WITH_VALUE", relation=rel, entity=n)))

        t_cfg = load_config(require(require(cfg, "templates"), "out"))
        e2e = {}
        for choice in require(rc, "entity_choices"):
            r_cfg = {"head_path": require(rc, "head_out"), "head_sha256": head_sha,
                     "min_entity_len": rc["min_entity_len"], "max_candidates": rc["max_candidates"],
                     "entity_choice": choice}
            fb = StepFallback(None, RelationClassifier(r_cfg, encoder=enc))
            lookups(fb)
            e2e[choice] = {"R_alone": eval_end_to_end(fb, rows, use_templates=False)}
            fb2 = StepFallback(StepTemplates(t_cfg), RelationClassifier(r_cfg, encoder=enc))
            lookups(fb2)
            e2e[choice]["T_then_R"] = eval_end_to_end(fb2, rows, use_templates=True)
            print(choice, json.dumps(e2e[choice]["R_alone"]))
        choices = require(rc, "entity_choices")
        chosen = max(choices, key=lambda c: (e2e[c]["R_alone"]["correct"], c == "longest_admissible"))
        r_cfg_doc = {
            "_note": "exp-046 (ADR 0052) R: the relation classifier fallback. Read only when a kg-eval config names it "
                     "(relation_classifier_config). head_sha256 is the freeze: the loader refuses any other head file. "
                     "entity_choice was picked on the held-out TRAIN slice (higher end-to-end accuracy), never on "
                     "eval data.",
            "version": "exp046-r-v1",
            "head_path": require(rc, "head_out"),
            "head_sha256": head_sha,
            "min_entity_len": rc["min_entity_len"],
            "max_candidates": rc["max_candidates"],
            "entity_choice": chosen,
        }
        (_REPO_ROOT / require(rc, "config_out")).write_text(json.dumps(r_cfg_doc, indent=1) + "\n", encoding="utf-8",
                                                           newline="\n")
        summary["classifier"] = {"created_utc": now_iso(), "head_out": require(rc, "head_out"), "head_sha256": head_sha,
                                 "config_out": require(rc, "config_out"), "model_size": size,
                                 "train_unique_texts": len(tx), "train_lines": int(tw.sum()),
                                 "classes": head["classes"], "heldout_gold_mask": gold_mask,
                                 "group_cv_by_pattern_on_build": group_cv, "end_to_end_heldout": e2e,
                                 "entity_choice": chosen}
        print(json.dumps({k: summary["classifier"][k] for k in ("head_sha256", "heldout_gold_mask", "entity_choice")}, indent=1))
        print("group_cv", group_cv["accuracy"])

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
