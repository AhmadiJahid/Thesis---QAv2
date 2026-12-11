#!/usr/bin/env python3
"""exp-046 (ADR 0052): fallbacks for MetaQA steps the strict template compiler cannot parse.

``scripts/evaluate_decompositions.py`` offers a step to these fallbacks only when its own
template compiler raised ``unsupported_template`` or ``cannot_infer_relation`` for it, and only
when a kg-eval config names them (``step_templates_config`` = T, ``relation_classifier_config``
= R). Without either key the compiler is exactly exp-039's.

T, train-derived step templates (``StepTemplates``). Every MetaQA 1-hop **train** question is a
single lookup whose topic entity is bracketed ("what film genre is [Disraeli]"). Masking the
bracket gives a wording pattern ("what film genre is [E]"); its (relation, direction) label is
the majority KB-derived label of the train questions with that pattern
(``scripts/exp046_build_step_models.py``). A step matches a pattern when the whole step, case and
spacing aside, is the pattern with any text in the slot; the slot text is the entity, exactly
as the existing templates capture it (resolved later by the unchanged executor lookup, plus the
exp-045 normaliser in the arms that use it). A step that matches several patterns takes the one
with the most literal text ("what is the genre of the film [E]" over "what is the genre of [E]").

R, a learned relation classifier (``RelationClassifier``). A frozen encoder (intfloat/e5-small-v2
at a pinned revision, mean pooling, L2-normalised) and a linear soft-max head trained on the
masked MetaQA train 1-hop questions map a step, with its entity masked by the repo's
placeholders (``[MOVIE]`` for a movie, ``[PERSON]`` for any other KB value; configs/masking.json),
to one of the (relation, direction) labels. The entity is found by word-bounded exact matching of
KB entity strings in the step (the matcher of ``scripts/metaqa_gold_path_check.py``), and a label
is admissible for a candidate only if the arm's own executor lookup resolves the candidate on
that side of the bipartite KB with at least one edge of that relation. Neither reads a gold
answer or the question.

For a placeholder step (``[#k]``) only the relation is supplied; the unchanged compiler then
decides the op from the step's wording and checks its type against step k (strict mode).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

SLOT = "[E]"
DIRECTIONS = ("fwd", "rev")
_MOVIE_PREFIX_RX = re.compile(r"^((?:the\s+)?(?:movie|film)\s+)(.+)$", re.I)
_TRAIL_RX = re.compile(r"[\s?]+$")
_WS_RX = re.compile(r"\s+")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_step(text: str) -> str:
    """The one normal form T and R see: curly apostrophe straightened, whitespace collapsed,
    trailing ``?`` removed (as the compiler's templates do; a title may end in "." or "!", and the
    executor restores a trailing "?" a KB name ends with). Case is kept (patterns match case-insensitively; the
    encoder is uncased)."""
    s = text.replace("’", "'")
    s = _WS_RX.sub(" ", s).strip()
    return _TRAIL_RX.sub("", s)


def label_str(relation: str, direction: str) -> str:
    return f"{relation}:{direction}"


def parse_label(label: str) -> Tuple[str, str]:
    rel, direction = label.rsplit(":", 1)
    if direction not in DIRECTIONS:
        raise ValueError(f"bad label {label!r}")
    return rel, direction


def split_movie_prefix(name: str) -> Tuple[str, Optional[str]]:
    """(movie, movie_unstripped): a leading "the film "/"the movie "/"film "/"movie " is cut,
    the unstripped name kept so a title that begins with the word still resolves (ADR 0045 item 8)."""
    m = _MOVIE_PREFIX_RX.match(name)
    if m:
        return m.group(2).strip(), name
    return name, None


# ============================================================ T: train-derived templates


def pattern_regex(pattern: str) -> "re.Pattern[str]":
    """``pattern`` holds exactly one ``[E]``; every other character is literal, spaces match any
    run of whitespace, the match is case-insensitive and spans the whole (normalised) step."""
    if pattern.count(SLOT) != 1:
        raise ValueError(f"template needs exactly one {SLOT}: {pattern!r}")
    before, after = pattern.split(SLOT)

    def lit(s: str) -> str:
        return r"\s+".join(re.escape(w) for w in s.split(" ")) if s else ""
    rx = "^" + lit(before) + r"(?P<e>.+?)" + lit(after) + "$"
    return re.compile(rx, re.I)


class StepTemplates:
    """T. ``cfg`` is configs/metaqa_step_templates_exp046.json (written by the builder, frozen)."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        rows = cfg.get("templates")
        if not isinstance(rows, list) or not rows:
            raise SystemExit("step templates config: 'templates' must be a non-empty list")
        self.version = cfg.get("version")
        self.templates: List[Tuple[str, str, str, "re.Pattern[str]"]] = []
        for r in rows:
            pat, rel, direction = r["pattern"], r["relation"], r["direction"]
            if direction not in DIRECTIONS:
                raise SystemExit(f"step templates config: bad direction {direction!r} for {pat!r}")
            self.templates.append((pat, rel, direction, pattern_regex(pat)))
        # most literal text first, then the pattern string: a fixed, total order
        self.templates.sort(key=lambda t: (-(len(t[0]) - len(SLOT)), t[0]))

    def match(self, step: str) -> Optional[Dict[str, str]]:
        s = norm_step(step)
        for pat, rel, direction, rx in self.templates:
            m = rx.match(s)
            if m:
                ent = m.group("e").strip()
                if ent:
                    return {"pattern": pat, "relation": rel, "direction": direction, "entity": ent}
        return None


# ============================================================ R: relation classifier


class KBMentions:
    """Word-bounded exact occurrences of KB entity strings in a text, longest first (the
    matching rule of ``metaqa_gold_path_check.entity_mentions``, indexed for speed)."""

    def __init__(self, entities: Sequence[str], min_len: int) -> None:
        self.entities = {e for e in entities if len(e) >= min_len}
        self.max_len = max((len(e) for e in self.entities), default=0)

    def mentions(self, text: str) -> List[Tuple[int, int, str]]:
        n = len(text)
        starts = [i for i in range(n) if i == 0 or not text[i - 1].isalnum()]
        ends = {j for j in range(1, n + 1) if j == n or not text[j].isalnum()}
        seen, out = set(), []
        for i in starts:
            for j in range(i + 1, min(n, i + self.max_len) + 1):
                if j in ends:
                    s = text[i:j]
                    if s in self.entities and s not in seen:
                        seen.add(s)
                        out.append((i, j, s))
        out.sort(key=lambda t: (-(t[1] - t[0]), t[0]))
        return out


class E5Encoder:
    """intfloat/e5-small-v2 (or the model the head names) at a pinned revision: ``prefix`` + text,
    mean pooling over the attention mask, L2-normalised. torch/transformers are imported only here,
    so a run without R never needs them."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        import torch  # noqa: F401  (only R needs it)
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.spec = spec
        self.tok = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
        self.model = AutoModel.from_pretrained(spec["model_id"], revision=spec["revision"])
        self.model.eval()
        self.prefix = spec.get("prefix", "")
        self.max_length = int(spec["max_length"])
        self.parameter_count = int(sum(p.numel() for p in self.model.parameters()))

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [self.prefix + t for t in texts[i:i + batch_size]]
                enc = self.tok(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                hid = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hid.dtype)
                emb = (hid * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                out.append(emb.cpu().numpy().astype(np.float64))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 0))


class LinearHead:
    """Soft-max over ``classes`` of ``x @ coef.T + intercept`` (a multinomial logistic regression)."""

    def __init__(self, head: Dict[str, Any]) -> None:
        self.classes: List[str] = list(head["classes"])
        self.coef = np.asarray(head["coef"], dtype=np.float64)
        self.intercept = np.asarray(head["intercept"], dtype=np.float64)
        if self.coef.shape != (len(self.classes), self.coef.shape[1]) or self.intercept.shape != (len(self.classes),):
            raise SystemExit("relation head: coef/intercept shapes do not match classes")

    def proba(self, x: np.ndarray) -> np.ndarray:
        z = x @ self.coef.T + self.intercept
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


class RelationClassifier:
    """R. ``cfg`` is configs/metaqa_relation_classifier_exp046.json; the head file's sha256 must
    equal the pinned one (the freeze). ``encoder`` may be injected (tests use a stub)."""

    def __init__(self, cfg: Dict[str, Any], encoder: Any = None) -> None:
        head_path = Path(cfg["head_path"])
        if not head_path.is_absolute():
            head_path = _REPO_ROOT / head_path
        got = sha256_file(head_path)
        if cfg.get("head_sha256") and got != cfg["head_sha256"]:
            raise SystemExit(f"relation head {head_path}: sha256 {got} != pinned {cfg['head_sha256']}")
        self.head_path, self.head_sha256 = head_path, got
        head = json.loads(head_path.read_text(encoding="utf-8"))
        self.head = LinearHead(head)
        self.encoder_spec = head["encoder"]
        self.placeholders = head["placeholders"]  # {"fwd": "[MOVIE]", "rev": "[PERSON]"}
        self.min_entity_len = int(cfg["min_entity_len"])
        self.max_candidates = int(cfg["max_candidates"])
        self.entity_choice = cfg["entity_choice"]
        if self.entity_choice not in ("joint_max_prob", "longest_admissible"):
            raise SystemExit(f"relation classifier: unknown entity_choice {self.entity_choice!r}")
        self._encoder = encoder
        self._cache: Dict[str, np.ndarray] = {}

    @property
    def encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = E5Encoder(self.encoder_spec)
        return self._encoder

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if todo:
            for t, row in zip(todo, self.head.proba(self.encoder.encode(todo))):
                self._cache[t] = row
        return np.stack([self._cache[t] for t in texts]) if texts else np.zeros((0, len(self.head.classes)))

    def prefetch(self, texts: Sequence[str]) -> None:
        """Embed many texts in batches up front (one forward pass per text is slow on CPU)."""
        self.proba(list(dict.fromkeys(texts)))

    def mask(self, step: str, start: int, end: int, direction: str) -> str:
        return norm_step(step[:start] + self.placeholders[direction] + step[end:])

    def best_label(self, text: str, admissible: Sequence[str]) -> Tuple[Optional[str], float]:
        p = self.proba([text])[0]
        best, bp = None, -1.0
        for i, c in enumerate(self.head.classes):
            if c in admissible and p[i] > bp:
                best, bp = c, float(p[i])
        return best, bp


# ============================================================ the fallback the compiler calls


class StepFallback:
    """What ``compile_decomposition(fallback=...)`` calls. ``bind`` gives it the arm's KB and
    entity lookups (the unchanged executor's, with the normaliser when the arm uses one)."""

    def __init__(self, templates: Optional[StepTemplates], classifier: Optional[RelationClassifier]) -> None:
        if templates is None and classifier is None:
            raise ValueError("a step fallback needs T, R or both")
        self.templates, self.classifier = templates, classifier
        self.counts: Counter = Counter()     # fallback steps in items that compiled, by source
        self.items_touched = 0               # compiled items with at least one fallback step
        self.item_records: List[dict] = []
        self._bound = False

    # ---- KB binding (R needs it; T does not)
    def bind(self, kg: Any, reverse_index: Dict[Tuple[str, int], set],
             movie_lookup: Callable[[str, str], int], value_lookup: Callable[[str, str], int]) -> None:
        self.kg, self.reverse_index = kg, reverse_index
        self.movie_lookup, self.value_lookup = movie_lookup, value_lookup
        self.relations = sorted({r for (r, _o) in reverse_index})
        if self.classifier is not None:
            self.mentions = KBMentions(list(kg.entity_to_id), self.classifier.min_entity_len)
        self._bound = True

    def start_item(self) -> None:
        self.item_records = []

    def end_item(self, compiled: bool) -> List[dict]:
        """The current item's fallback steps; counted in the summary only when the item compiled."""
        recs = self.item_records
        self.item_records = []
        if compiled:
            self.counts.update(r["source"] for r in recs)
            self.items_touched += bool(recs)
        return recs

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"steps_by_source": dict(self.counts), "items_with_fallback_steps": self.items_touched,
                               "templates": self.templates is not None, "classifier": self.classifier is not None}
        if self.templates is not None:
            out["templates_version"] = self.templates.version
        if self.classifier is not None:
            out["classifier_head_sha256"] = self.classifier.head_sha256
            out["classifier_entity_choice"] = self.classifier.entity_choice
        return out

    def _record(self, rec: dict) -> None:
        self.item_records.append(rec)

    # ---- admissibility of a label for a named candidate (KB only, no gold)
    def _admissible(self, name: str) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {"fwd": [], "rev": []}
        try:
            mid = self.movie_lookup(name, "")
            rels = {r for r, _o in self.kg.out_adj[mid]}
            out["fwd"] = [label_str(r, "fwd") for r in sorted(rels)]
        except KeyError:
            pass
        for r in self.relations:
            try:
                vid = self.value_lookup(name, r)
            except KeyError:
                continue
            if self.reverse_index.get((r, vid)):
                out["rev"].append(label_str(r, "rev"))
        return out

    # ---- a named step (no placeholder): (op, relation, movie, movie_unstripped, entity)
    def named_step(self, step: str) -> Optional[Dict[str, Any]]:
        if self.templates is not None:
            m = self.templates.match(step)
            if m is not None:
                rec = {"source": "template", "pattern": m["pattern"], "relation": m["relation"],
                       "direction": m["direction"], "entity": m["entity"]}
                self._record(rec)
                return rec
        if self.classifier is not None:
            if not self._bound:
                raise RuntimeError("StepFallback.bind() must run before the classifier is used")
            rec = self._classify_named(step)
            if rec is not None:
                self._record(rec)
                return rec
        return None

    def candidate_texts(self, step: str) -> List[str]:
        """Every masked text ``_classify_named`` may score for ``step`` (for ``prefetch``)."""
        clf = self.classifier
        s = norm_step(step)
        out = []
        for start, end, name in self.mentions.mentions(s)[: clf.max_candidates]:
            adm = self._admissible(name)
            out += [clf.mask(s, start, end, d) for d in DIRECTIONS if adm[d]]
        return out

    def _classify_named(self, step: str) -> Optional[Dict[str, Any]]:
        clf = self.classifier
        s = norm_step(step)
        cands = self.mentions.mentions(s)[: clf.max_candidates]
        best = None  # (prob, length, -start, rec), compared on the first three
        for start, end, name in cands:  # longest first, then leftmost
            adm = self._admissible(name)
            for direction in DIRECTIONS:
                if not adm[direction]:
                    continue
                label, p = clf.best_label(clf.mask(s, start, end, direction), adm[direction])
                if label is None:
                    continue
                rel, d = parse_label(label)
                key = (p, end - start, -start)
                if best is None or key > best[:3]:
                    best = (*key, {"source": "classifier", "relation": rel, "direction": d,
                                   "entity": name, "prob": round(p, 6)})
            # longest_admissible: the first (longest) candidate with any admissible label wins
            if clf.entity_choice == "longest_admissible" and best is not None:
                break
        return best[3] if best is not None else None

    # ---- a placeholder step: the relation only
    def placeholder_relation(self, step: str, worded_reverse: bool) -> Optional[Dict[str, Any]]:
        if self.templates is not None:
            m = self.templates.match(step)
            if m is not None and re.fullmatch(r"(?:(?:the\s+)?(?:movie|film)s?\s+)?\[#\d+\]", m["entity"], re.I):
                rec = {"source": "template", "pattern": m["pattern"], "relation": m["relation"],
                       "direction": m["direction"], "entity": m["entity"]}
                self._record(rec)
                return rec
        if self.classifier is not None:
            clf = self.classifier
            direction = "rev" if worded_reverse else "fwd"
            s = norm_step(step)
            text = re.sub(r"\[#\d+\]", clf.placeholders[direction], s)
            admissible = [c for c in clf.head.classes if c.endswith(":" + direction)]
            label, p = clf.best_label(text, admissible)
            if label is not None:
                rel, d = parse_label(label)
                rec = {"source": "classifier", "relation": rel, "direction": d, "entity": None, "prob": round(p, 6)}
                self._record(rec)
                return rec
        return None


def load_step_fallback(templates_cfg: Optional[Dict[str, Any]], classifier_cfg: Optional[Dict[str, Any]],
                       encoder: Any = None) -> Optional[StepFallback]:
    if templates_cfg is None and classifier_cfg is None:
        return None
    t = StepTemplates(templates_cfg) if templates_cfg is not None else None
    r = RelationClassifier(classifier_cfg, encoder=encoder) if classifier_cfg is not None else None
    return StepFallback(t, r)


__all__: Sequence[str] = ("KBMentions", "RelationClassifier", "StepFallback", "StepTemplates",
                          "load_step_fallback", "norm_step", "pattern_regex", "split_movie_prefix")
