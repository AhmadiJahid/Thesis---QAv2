#!/usr/bin/env python3
"""
Compile predicted MetaQA decompositions into KG query ops and execute them.

A decomposition "executes" when every step maps onto a supported template and the
resulting op chain runs against the MetaQA KG. The output is a compile/execute rate
with a reason breakdown, plus (optionally) the per-item success / compile-fail /
exec-fail dumps used for error analysis.

Ported from v1 ``scripts/evaluate_decompositions.py``. Adapted for v2: the kb path,
row cap and output directory come from ``configs/metaqa_kg_eval.json``, the run
writes the standard config/metrics/notes trail, and the ``scripts.kg`` import is a
plain module import so the script runs from any working directory.

The step-template regexes and relation rules below are deliberately still code:
they are a compiler for MetaQA's question grammar, not hyperparameters.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kg import MetaQAKG, build_metaqa_kg  # noqa: E402
from metaqa_entity_normaliser import EntityNormaliser, resolve  # noqa: E402
from metaqa_step_fallback import StepFallback, split_movie_prefix  # noqa: E402
from run_artifacts import now_iso, write_run_artifacts  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path, runs_path  # noqa: E402
from seeding import set_global_seed  # noqa: E402


# ============================================================
# EXPECTED KG INTERFACE
# ============================================================
# kg must have:
# - kg.triples: List[Tuple[int, str, int]]        (sid, rel, oid)
# - kg.out_adj: Dict[int, List[Tuple[str, int]]]  sid -> [(rel, oid)...]
# - kg.entity_to_id: Dict[str, int]
# - kg.id_to_entity: List[str]
# ============================================================


def build_reverse_index(kg: MetaQAKG) -> Dict[Tuple[str, int], Set[int]]:
    rev: Dict[Tuple[str, int], Set[int]] = defaultdict(set)
    for sid, rel, oid in kg.triples:
        rev[(rel, oid)].add(sid)
    return rev


# ============================================================
# Compiler: decomposition English -> query ops
# ============================================================

OpType = Literal[
    "VALUES_OF_MOVIE",            # movie -> values
    "MOVIES_WITH_VALUE",          # value -> movies (reverse index)
    "PROJECT_VALUES_FROM_MOVIES"  # movieset -> values
]


@dataclass(frozen=True)
class StepOp:
    op: OpType
    relation: str
    movie: Optional[str] = None        # for VALUES_OF_MOVIE
    entity: Optional[str] = None       # for MOVIES_WITH_VALUE (explicit value entity)
    ref_step: Optional[int] = None     # for MOVIES_WITH_VALUE (values from a previous step)
    # The name with its "the film"/"the movie" prefix kept. Tried only when ``movie`` is not
    # a KB entity, because some titles begin with the word ("Movie 43", "Film Geek").
    movie_unstripped: Optional[str] = None


PLACEHOLDER_RX = re.compile(r"\[#(\d+)\]")
STEP_PREFIX_RX = re.compile(r"^\s*\d+\.\s*")


def normalize_step_text(step_line: str) -> str:
    step = STEP_PREFIX_RX.sub("", step_line).strip()
    return step.replace("’", "'").strip()


# ---- Relation inference ----
# We infer the *target KG relation* needed for the step.
# IMPORTANT: many "actor" wordings all map to MetaQA's starred_actors relation.
REL_RULES: List[Tuple[re.Pattern, str]] = [
    # Actors (movie <-> actor)
    (re.compile(r"\b(actor|actors|acted|act|starred|star|appeared|appear|played|cast|co-starred|co-star)\b", re.I), "starred_actors"),

    # Directors
    (re.compile(r"\b(director|directed|direct)\b", re.I), "directed_by"),

    # Writers / screenwriters
    # "write"/"writes"/"writing" were missing: "What movies did X write?" failed as
    # cannot_infer_relation (exp-039 Phase A, 21/100 gold-like 2-hop rows).
    (re.compile(r"\b(writer|writers|write|writes|writing|wrote|written|screenwriter|screenwriters|scriptwriter|scriptwriters|screenplay)\b", re.I), "written_by"),

    # Genres / types (MetaQA uses has_genre)
    (re.compile(r"\b(genre|genres|type|types)\b", re.I), "has_genre"),

    # Languages
    (re.compile(r"\b(language|languages)\b", re.I), "in_language"),

    # Years / release dates (MetaQA uses release_year)
    (re.compile(r"\b(release year|release years|released|release date|release dates|year|years)\b", re.I), "release_year"),

    # Tags / ratings / votes
    (re.compile(r"\b(tags?|tagged)\b", re.I), "has_tags"),
    (re.compile(r"\b(imdb rating)\b", re.I), "has_imdb_rating"),
    (re.compile(r"\b(imdb votes)\b", re.I), "has_imdb_votes"),
]


def infer_relation(step: str) -> str:
    for rx, rel in REL_RULES:
        if rx.search(step):
            return rel
    raise ValueError(f"Cannot infer relation from: {step!r}")


# ---- Step template patterns ----

# A) Person -> movies (reverse lookup): "What movies did PERSON star in?"
RX_PERSON_DID_VERB_IN = re.compile(
    r"^what\s+(movies|films).*\b(did|does|was|were)\b\s+(?P<person>.+?)\s+(?:an\s+)?(?:actor\s+)?(?:act|acted|star|starred|appear|appeared).*\bin\??$",
    re.I,
)
# "What movies was PERSON in?"
RX_PERSON_WAS_IN = re.compile(
    r"^what\s+(movies|films).*\bwas\b\s+(?P<person>.+?)\s+\bin\??$",
    re.I,
)
# "What movies did PERSON direct / write?"
RX_PERSON_DIRECT_WRITE = re.compile(
    r"^what\s+(movies|films).*\b(did|does)\b\s+(?P<person>.+?)\s+\b(direct|directed|write|wrote)\b.*\??$",
    re.I,
)

# Every template that captures a movie name strips an optional "the movie" / "the film" /
# "movie" / "film" in front of it (MetaQA's own question wording: "who directed the film
# Patch Adams"). A bare leading "The" is part of the title ("The Order") and is kept. The
# unstripped name is kept too (StepOp.movie_unstripped) for titles that begin with the word.
_MOVIE_PREFIX = r"(?P<pfx>(?:the\s+)?(?:movie|film)\s+)?"

# B) Movie -> values (forward lookup)
RX_WHO_DIRECTED_MOVIE = re.compile(r"^who\s+directed\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)
RX_WHO_WROTE_MOVIE = re.compile(
    r"^who\s+(?:wrote|is\s+the\s+writer\s+of|is\s+the\s+screenwriter\s+of|is\s+listed\s+as\s+screenwriter\s+of)\s+"
    + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$",
    re.I,
)
RX_WHO_STARRED_IN_MOVIE = re.compile(
    r"^who\s+(?:starred|acted|appeared)\s+in\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)
RX_WHO_ARE_ACTORS_IN_MOVIE = re.compile(
    r"^who\s+(?:are|were)\s+the\s+(?:actors|actor|cast)\s+in\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)
RX_WHAT_ACTORS_IN_MOVIE = re.compile(
    r"^what\s+(?:actors|actor|cast)\s+(?:were|was|are)\s+in\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)

# C) Movie -> values with "of"
RX_WHO_IS_THE_X_OF_MOVIE = re.compile(r"^who\s+is\s+the\s+.+?\s+of\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)

# D) Movie -> values with "was MOVIE directed by / written by"
RX_WHAT_MOVIES_WAS_MOVIE_DIRECTED_BY = re.compile(
    r"^what\s+movies?\s+was\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\s+directed\s+by\??$", re.I)
RX_WHAT_MOVIES_WAS_MOVIE_WRITTEN_BY = re.compile(
    r"^what\s+movies?\s+was\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\s+(?:screenplay\s+)?written\s+by\??$", re.I)

# F) Movie -> attribute values, and attribute value -> movies (exp-039, ADR 0045).
# v1 covered only the people relations by name. MetaQA's schema has nine relations, and its
# 1-hop question types and the repo's MetaQA few-shot pool (few_shot/few_shot_decompositions.json:
# "What terms are applicable to Love Is Strange?", "Describe Winchester '73.", "What movies
# are about shakespearean?") also ask for genre, release year, language and tags, which no
# template compiled.
RX_WHAT_IS_THE_X_OF_MOVIE = re.compile(
    r"^(?:what|which)\s+(?:is|are|was|were)\s+the\s+.+?\s+of\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\??$", re.I)
RX_WHAT_ATTR_IS_MOVIE = re.compile(
    r"^(?:what|which)\s+(?:genres?|types?|languages?)\s+(?:is|are|was|were)\s+" + _MOVIE_PREFIX
    + r"(?P<movie>.+?)(?:\s+in)?\??$", re.I)
RX_WHEN_WAS_MOVIE_RELEASED = re.compile(
    r"^(?:when|what\s+year)\s+(?:was|were)\s+" + _MOVIE_PREFIX + r"(?P<movie>.+?)\s+released\??$", re.I)
RX_WORDS_DESCRIBE_MOVIE = re.compile(
    r"^(?:(?:what|which)\s+(?:words|terms|tags)\s+(?:describe|are\s+applicable\s+to|apply\s+to)\s+|describe\s+)"
    + _MOVIE_PREFIX + r"(?P<movie>.+?)[?.]?$", re.I)
RX_MOVIES_ABOUT_VALUE = re.compile(
    r"^what\s+(?:movies|films)\s+(?:are\s+about|have\s+the\s+tags?)\s+(?P<value>.+?)\??$", re.I)

# E) Placeholder-based steps
# "What other movies were directed by [#1]?" -> MOVIES_WITH_VALUE(ref_step=1)
RX_OTHER_MOVIES_BY_PLACEHOLDER = re.compile(r"^what\s+other\s+(movies|films).*\bby\b\s+\[#(?P<k>\d+)\]\??$", re.I)

# If a step contains [#k] and is NOT "other movies by [#k]", it is almost always a
# projection from the movie set produced by step k.
RX_PROJECT_VALUES_FROM_MOVIESET = re.compile(r"^(who|what|when).*\[#(?P<k>\d+)\].*$", re.I)

# A placeholder step whose wording asks for MOVIES ("What (other) films did [#1] direct?",
# "Which movies are tagged with [#2]?") is a reverse lookup and needs [#k] to hold values;
# any other placeholder step ("Who directed [#1]?", "What genres are [#2]?") is a projection
# and needs [#k] to hold movies.
RX_ASKS_FOR_MOVIES = re.compile(r"^(?:in\s+)?(?:what|which)\s+(?:other\s+)?(?:movies|films)\b", re.I)


class TypeMismatchError(Exception):
    """Strict mode: a placeholder step's wording needs the other kind of set than the
    step it references produces (e.g. "Who directed [#1]?" when [#1] is a set of people)."""


#: What each op produces. MetaQA's KB is bipartite: every triple is movie -> value, so a
#: step's output is either a movie set or a value set (people, genres, years, ...).
_OUTPUT_KIND = {
    "VALUES_OF_MOVIE": "values",
    "MOVIES_WITH_VALUE": "movies",
    "PROJECT_VALUES_FROM_MOVIES": "values",
}


def compile_decomposition(
    decomposition: str,
    strict: bool = False,
    repairs: Optional[List[int]] = None,
    fallback: Optional[StepFallback] = None,
) -> List[StepOp]:
    """Compile a numbered decomposition into KG ops.

    ``fallback`` (exp-046, ADR 0052; None = exp-039's compiler, unchanged): a
    ``metaqa_step_fallback.StepFallback`` that is offered only the steps this compiler cannot
    parse (``_fallback_step``).

    ``strict`` (exp-039's primary scoring mode, ADR 0045 item 7): a placeholder step's
    wording decides its direction (RX_ASKS_FOR_MOVIES), and a step whose wording needs the
    other kind of set than step k produced raises ``TypeMismatchError`` (compile error
    ``type_mismatch``). Lenient (``strict=False``, the secondary mode) repairs such a step
    by following what step k produced, as described below, and appends the 1-based step
    number to ``repairs`` when given, so the repaired count is reported.

    A placeholder step's direction is decided by what the step it references produces,
    not by its wording alone. If ``[#k]`` holds values (people, genres, ...), the only
    reading with a non-empty answer in a bipartite movie KB is the reverse lookup
    value -> movies ("What movies did [#1] direct?"); compiling it as a forward
    projection from those values - as the v1 compiler did unless the step said
    "what other movies ... by [#k]" - executes to an empty set for every such step
    (exp-039 Phase A: 71/100 natural-phrasing 3-hop gold-like rows). If ``[#k]`` holds
    movies, the step is a projection movie -> values. A reference to a step that does
    not exist yet keeps the projection op, so execution reports it as a bad reference.
    """
    lines = [ln.strip() for ln in decomposition.split("\n") if ln.strip()]
    ops: List[StepOp] = []

    for ln in lines:
        step = normalize_step_text(ln)
        if fallback is None:
            _compile_step(step, ops, strict, repairs)
            continue
        # exp-046 (ADR 0052): a step the template compiler cannot parse (unsupported_template
        # or cannot_infer_relation) is offered to the fallback; a step it parses is never
        # offered, so every step that compiled before compiles to the same op.
        n_rep = len(repairs) if repairs is not None else 0
        try:
            _compile_step(step, ops, strict, repairs)
        except (NotImplementedError, ValueError):
            if repairs is not None:
                del repairs[n_rep:]
            if not _fallback_step(step, ops, strict, repairs, fallback):
                raise

    return ops


def _compile_step(
    step: str,
    ops: List[StepOp],
    strict: bool,
    repairs: Optional[List[int]],
    rel_override: Optional[str] = None,
) -> None:
    """Compile one normalised step and append its op to ``ops`` (the template compiler of
    exp-039, unchanged; it was the loop body of ``compile_decomposition``). ``rel_override``
    (exp-046 fallback only) supplies the relation in place of ``infer_relation``."""
    # Inferred lazily: a template with a fixed relation ("Which words describe M?")
    # must not fail on a step whose wording names no relation keyword. A step that
    # needs an inferred relation and has none still fails as cannot_infer_relation,
    # and so does a step that matches no template and names no relation (unchanged).
    if rel_override is not None:
        rel, rel_error = rel_override, None
    else:
        try:
            rel = infer_relation(step)
            rel_error = None
        except ValueError as exc:
            rel, rel_error = None, exc

    ph = PLACEHOLDER_RX.search(step)
    has_ph = ph is not None

    # ----- 1) Placeholder steps -----
    m = RX_OTHER_MOVIES_BY_PLACEHOLDER.match(step)
    if m:
        # reverse lookup: values from step k -> movies
        k = int(m.group("k"))
        ref_kind = _OUTPUT_KIND[ops[k - 1].op] if 1 <= k <= len(ops) else None
        if strict and ref_kind == "movies":
            raise TypeMismatchError(f"step {len(ops) + 1} asks for movies by [#{k}], which holds movies")
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation=_need(rel, rel_error), ref_step=k))
        return

    if has_ph:
        k = int(ph.group(1))
        ref_kind = _OUTPUT_KIND[ops[k - 1].op] if 1 <= k <= len(ops) else None
        worded_reverse = bool(RX_ASKS_FOR_MOVIES.match(step))
        needs = "values" if worded_reverse else "movies"
        if ref_kind is not None and ref_kind != needs:
            if strict:
                raise TypeMismatchError(
                    f"step {len(ops) + 1} needs [#{k}] to hold {needs}, but step {k} produces {ref_kind}")
            if repairs is not None:
                repairs.append(len(ops) + 1)
        if ref_kind == "values" or (ref_kind is None and worded_reverse):
            ops.append(StepOp(op="MOVIES_WITH_VALUE", relation=_need(rel, rel_error), ref_step=k))
        else:
            ops.append(StepOp(op="PROJECT_VALUES_FROM_MOVIES", relation=_need(rel, rel_error), ref_step=k))
        return

    # ----- 2) Non-placeholder steps -----
    m = RX_PERSON_DID_VERB_IN.match(step)
    if m:
        person = m.group("person").strip().rstrip("?")
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation=_need(rel, rel_error), entity=person))
        return

    m = RX_PERSON_WAS_IN.match(step)
    if m:
        person = m.group("person").strip().rstrip("?")
        # Almost always a filmography question => starred_actors
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation="starred_actors", entity=person))
        return

    m = RX_PERSON_DIRECT_WRITE.match(step)
    if m:
        person = m.group("person").strip().rstrip("?")
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation=_need(rel, rel_error), entity=person))
        return

    m = RX_WHO_DIRECTED_MOVIE.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="directed_by", **_movie(m))
        )
        return

    m = RX_WHO_WROTE_MOVIE.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="written_by", **_movie(m))
        )
        return

    m = RX_WHO_STARRED_IN_MOVIE.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="starred_actors", **_movie(m))
        )
        return

    m = RX_WHO_ARE_ACTORS_IN_MOVIE.match(step) or RX_WHAT_ACTORS_IN_MOVIE.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="starred_actors", **_movie(m))
        )
        return

    m = RX_WHO_IS_THE_X_OF_MOVIE.match(step)
    if m:
        kw = _movie(m)
        ops.append(StepOp(op="VALUES_OF_MOVIE", relation=_infer_without(step, kw["movie"]), **kw))
        return

    m = RX_WHAT_MOVIES_WAS_MOVIE_DIRECTED_BY.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="directed_by", **_movie(m))
        )
        return

    m = RX_WHAT_MOVIES_WAS_MOVIE_WRITTEN_BY.match(step)
    if m:
        ops.append(
            StepOp(op="VALUES_OF_MOVIE", relation="written_by", **_movie(m))
        )
        return

    m = RX_WHAT_IS_THE_X_OF_MOVIE.match(step) or RX_WHAT_ATTR_IS_MOVIE.match(step)
    if m:
        kw = _movie(m)
        ops.append(StepOp(op="VALUES_OF_MOVIE", relation=_infer_without(step, kw["movie"]), **kw))
        return

    m = RX_WHEN_WAS_MOVIE_RELEASED.match(step)
    if m:
        ops.append(StepOp(op="VALUES_OF_MOVIE", relation="release_year", **_movie(m, strip="")))
        return

    m = RX_WORDS_DESCRIBE_MOVIE.match(step)
    if m:
        ops.append(StepOp(op="VALUES_OF_MOVIE", relation="has_tags", **_movie(m, strip="?.")))
        return

    m = RX_MOVIES_ABOUT_VALUE.match(step)
    if m:
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation="has_tags", entity=m.group("value").strip().rstrip("?")))
        return

    if rel is None:
        raise rel_error  # type: ignore[misc]
    raise NotImplementedError(f"Unsupported step template: {step!r}")


def _fallback_step(
    step: str,
    ops: List[StepOp],
    strict: bool,
    repairs: Optional[List[int]],
    fallback: StepFallback,
) -> bool:
    """exp-046 (ADR 0052): compile a step the template compiler could not parse with T and/or R.

    A placeholder step gets only its relation from the fallback; the unchanged compiler then
    decides its op from the wording and type-checks it against step k (``TypeMismatchError``
    in strict mode propagates as before). A named step gets its op from the fallback's
    (relation, direction, entity). False when the fallback has no answer (the caller re-raises
    the compiler's own error, so the failure class is unchanged)."""
    if PLACEHOLDER_RX.search(step):
        rec = fallback.placeholder_relation(step, worded_reverse=bool(RX_ASKS_FOR_MOVIES.match(step)))
        if rec is None:
            return False
        rec["step"] = len(ops) + 1
        _compile_step(step, ops, strict, repairs, rel_override=rec["relation"])
        return True
    rec = fallback.named_step(step)
    if rec is None:
        return False
    rec["step"] = len(ops) + 1
    if rec["direction"] == "fwd":
        movie, unstripped = split_movie_prefix(rec["entity"])
        ops.append(StepOp(op="VALUES_OF_MOVIE", relation=rec["relation"], movie=movie, movie_unstripped=unstripped))
    else:
        ops.append(StepOp(op="MOVIES_WITH_VALUE", relation=rec["relation"], entity=rec["entity"]))
    return True


def _movie(m: "re.Match[str]", strip: str = "?") -> Dict[str, Optional[str]]:
    """StepOp keyword args for a captured movie name: stripped, plus the unstripped form
    when a "the film"-style prefix was removed."""
    movie = m.group("movie").strip().rstrip(strip)
    pfx = m.groupdict().get("pfx")
    return {"movie": movie, "movie_unstripped": (pfx + movie) if pfx else None}


def _need(rel: Optional[str], err: Optional[ValueError]) -> str:
    if rel is None:
        raise err if err is not None else ValueError("no relation")
    return rel


def _infer_without(step: str, entity: str) -> str:
    """Infer the relation from the step with the entity's own words removed, so a title
    such as "A Star Is Born" cannot select starred_actors."""
    return infer_relation(step.replace(entity, " "))


# ============================================================
# Executor
# ============================================================


class KGExecutionError(Exception):
    pass


class EmptyResultError(Exception):
    """The chain ran but its final step produced no entity.

    MetaQA gold answer sets are never empty, so an empty result is a failure of the
    decomposition (or of its compilation), never an answer. It is reported as its own
    execution-error class so it cannot pass as a silent success.
    """


def must_entity_id(kg: MetaQAKG, name: str) -> int:
    if name in kg.entity_to_id:
        return kg.entity_to_id[name]
    # The compiler strips a trailing "?" (the step's question mark), which also strips it
    # from KB names that end in one, e.g. "What Ever Happened to Baby Jane?". Retry with it
    # restored; a name is only ever matched exactly as the KB spells it.
    if name + "?" in kg.entity_to_id:
        return kg.entity_to_id[name + "?"]
    raise KeyError(name)


def movie_id(kg: MetaQAKG, op: StepOp, normaliser: Optional[EntityNormaliser] = None) -> int:
    """The KB id of a VALUES_OF_MOVIE op's movie.

    The unstripped name is tried first: "Movie 43" is a title, while the stripped "43" could
    be some other KB string. A phrase like "the film Patch Adams" is no KB entity, so the
    stripped name is used for it.

    With an entity normaliser (exp-045, off unless a config names one) the same two exact
    lookups run first, unchanged; only when both fail is the normaliser tried on the stripped,
    then the unstripped name."""
    if op.movie_unstripped is not None:
        try:
            return must_entity_id(kg, op.movie_unstripped)
        except KeyError:
            pass
    if normaliser is None:
        return must_entity_id(kg, op.movie or "")
    try:
        return must_entity_id(kg, op.movie or "")
    except KeyError:
        pass
    for name in (op.movie or "", op.movie_unstripped):
        if name:
            try:
                return resolve(kg, name, must_entity_id, normaliser, relation=op.relation, value_side=False)
            except KeyError:
                continue
    raise KeyError(op.movie or "")


def value_entity_id(kg: MetaQAKG, op: StepOp, normaliser: Optional[EntityNormaliser] = None) -> int:
    """The KB id of a MOVIES_WITH_VALUE op's named value (the exact lookup without a normaliser)."""
    if normaliser is None:
        return must_entity_id(kg, op.entity or "")
    return resolve(kg, op.entity or "", must_entity_id, normaliser, relation=op.relation, value_side=True)


def topic_entity_id(
    kg: MetaQAKG, ops: List[StepOp], normaliser: Optional[EntityNormaliser] = None
) -> Optional[int]:
    """The KB id of the entity the first step names (its movie or value), if any."""
    if not ops:
        return None
    try:
        if ops[0].op == "VALUES_OF_MOVIE":
            return movie_id(kg, ops[0], normaliser)
        return value_entity_id(kg, ops[0], normaliser) if ops[0].entity is not None else None
    except KeyError:
        return None


def exec_ops(
    kg: MetaQAKG,
    reverse_index: Dict[Tuple[str, int], Set[int]],
    ops: List[StepOp],
    exclude_topic: bool = False,
    normaliser: Optional[EntityNormaliser] = None,
) -> Set[int]:
    """Execute ops sequentially; returns the ID set produced by the last op.

    With ``exclude_topic``, the entity named by step 1 (the question's topic entity) is
    removed from the result of every later step. This is MetaQA's gold convention for
    multi-hop questions: "who co-directed with X" does not answer X, and "genres of films
    by the director of M" ranges over the director's *other* films. Measured on the v1
    100/hop set (exp-039 Phase A, scripts/metaqa_gold_path_check.py): without it 42/100
    2-hop and 48/100 3-hop gold sets are reachable by no relation path; with it 100/100
    are. A one-step chain is untouched (1-hop gold keeps the topic, e.g. the documentary
    "Lemmy" starring Lemmy).

    Raises ``EmptyResultError`` when the final step produces no entity.
    """
    results: Dict[int, Set[int]] = {}
    topic = topic_entity_id(kg, ops, normaliser) if exclude_topic else None

    def _store(i: int, ids: Set[int]) -> None:
        if topic is not None and i > 1:
            ids = ids - {topic}
        results[i] = ids

    for i, op in enumerate(ops, start=1):
        if op.op == "VALUES_OF_MOVIE":
            if not op.movie:
                raise KGExecutionError(f"Step {i} missing movie")
            mid = movie_id(kg, op, normaliser)
            _store(i, {oid for rel, oid in kg.out_adj[mid] if rel == op.relation})
            continue

        if op.op == "MOVIES_WITH_VALUE":
            movie_ids: Set[int] = set()

            if op.entity is not None:
                vid = value_entity_id(kg, op, normaliser)
                movie_ids |= reverse_index.get((op.relation, vid), set())
                _store(i, movie_ids)
                continue

            if op.ref_step is not None:
                prev_vals = results.get(op.ref_step)
                if prev_vals is None:
                    raise KGExecutionError(f"Step {i} refers to missing step #{op.ref_step}")
                for vid in prev_vals:
                    movie_ids |= reverse_index.get((op.relation, vid), set())
                _store(i, movie_ids)
                continue

            raise KGExecutionError(f"Step {i} missing entity/ref")

        if op.op == "PROJECT_VALUES_FROM_MOVIES":
            if op.ref_step is None:
                raise KGExecutionError(f"Step {i} missing ref_step")
            prev_movies = results.get(op.ref_step)
            if prev_movies is None:
                raise KGExecutionError(f"Step {i} refers to missing step #{op.ref_step}")

            vals: Set[int] = set()
            for mid in prev_movies:
                for rel, oid in kg.out_adj[mid]:
                    if rel == op.relation:
                        vals.add(oid)
            _store(i, vals)
            continue

        raise KGExecutionError(f"Unknown op: {op.op}")

    final = results[len(ops)]
    if not final:
        raise EmptyResultError(f"step {len(ops)} produced no entity")
    return final


# ============================================================
# Decomposition rate (compile + execute) with reason breakdown
# ============================================================


@dataclass
class DecompositionMetrics:
    total: int
    compiled_ok: int
    executed_ok: int
    compile_fail: int
    exec_fail: int
    compile_fail_reasons: Counter
    exec_fail_reasons: Counter
    compile_mode: str = "lenient"
    repaired_items: int = 0
    # exp-045: only set when an entity normaliser ran, so every earlier run's dict is unchanged.
    entity_normaliser: Optional[Dict[str, Any]] = None
    # exp-046: only set when a step fallback (T and/or R) ran.
    step_fallback: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        out = {
            "total": self.total,
            "compiled_ok": self.compiled_ok,
            "executed_ok": self.executed_ok,
            "compile_fail": self.compile_fail,
            "exec_fail": self.exec_fail,
            "compiled_ok_rate": self.compiled_ok / self.total if self.total else 0.0,
            "executed_ok_rate": self.executed_ok / self.total if self.total else 0.0,
            "compile_fail_reasons": dict(self.compile_fail_reasons),
            "exec_fail_reasons": dict(self.exec_fail_reasons),
            "compile_mode": self.compile_mode,
            # Lenient mode only: items with at least one placeholder step whose direction was
            # repaired from its wording to what the referenced step produced (0 in strict mode,
            # where such a step is a type_mismatch compile failure instead).
            "repaired_items": self.repaired_items,
        }
        if self.entity_normaliser is not None:
            out["entity_normaliser"] = self.entity_normaliser
        if self.step_fallback is not None:
            out["step_fallback"] = self.step_fallback
        return out


def evaluate_decomposition_rate(
    kg: MetaQAKG,
    results_json_path: str | Path,
    max_items: Optional[int] = None,
    output_dir: Optional[str | Path] = None,
    exclude_topic: bool = False,
    strict: bool = False,
    entity_normaliser: Optional[EntityNormaliser] = None,
    step_fallback: Optional[StepFallback] = None,
) -> DecompositionMetrics:
    items = json.loads(Path(results_json_path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("results.json must be a list of dicts")

    if max_items is not None:
        items = items[:max_items]

    reverse_index = build_reverse_index(kg)
    if step_fallback is not None:
        # exp-046: R's admissibility check uses this arm's own executor lookups (with its
        # normaliser, if any), never a gold answer.
        step_fallback.bind(
            kg, reverse_index,
            movie_lookup=lambda name, rel: movie_id(kg, StepOp(op="VALUES_OF_MOVIE", relation=rel, movie=name),
                                                    entity_normaliser),
            value_lookup=lambda name, rel: value_entity_id(
                kg, StepOp(op="MOVIES_WITH_VALUE", relation=rel, entity=name), entity_normaliser),
        )

    compile_fail_reasons: Counter = Counter()
    exec_fail_reasons: Counter = Counter()
    compiled_ok = executed_ok = compile_fail = exec_fail = repaired_items = 0

    success_items: List[dict] = []
    compile_fail_items: List[dict] = []
    exec_fail_items: List[dict] = []

    for it in items:
        dec = it.get("decomposition")
        if not isinstance(dec, str) or not dec.strip():
            compile_fail += 1
            compile_fail_reasons["missing_decomposition"] += 1
            compile_fail_items.append({**it, "error_reason": "missing_decomposition"})
            continue

        repaired: List[int] = []
        if step_fallback is not None:
            step_fallback.start_item()
        try:
            ops = compile_decomposition(dec, strict=strict, repairs=repaired, fallback=step_fallback)
        except TypeMismatchError as exc:
            compile_fail += 1
            compile_fail_reasons["type_mismatch"] += 1
            compile_fail_items.append({**it, "error_reason": f"type_mismatch: {exc}"})
            continue
        except NotImplementedError:
            compile_fail += 1
            compile_fail_reasons["unsupported_template"] += 1
            compile_fail_items.append({**it, "error_reason": "unsupported_template"})
            continue
        except ValueError:
            compile_fail += 1
            compile_fail_reasons["cannot_infer_relation"] += 1
            compile_fail_items.append({**it, "error_reason": "cannot_infer_relation"})
            continue
        except Exception as exc:
            compile_fail += 1
            compile_fail_reasons["compile_error_other"] += 1
            compile_fail_items.append({**it, "error_reason": f"compile_error_other: {exc}"})
            continue

        compiled_ok += 1
        if repaired:
            repaired_items += 1
        # exp-046: the steps T/R compiled in this item, on its dump row only when a fallback runs.
        if step_fallback is not None:
            it = {**it, "step_fallback": step_fallback.end_item(compiled=True)}

        # exp-045: the rules that resolved a lookup in this item, recorded on its dump row
        # only when a normaliser runs (no extra key otherwise).
        if entity_normaliser is not None:
            entity_normaliser.start_item()
        try:
            try:
                results = exec_ops(kg, reverse_index, ops, exclude_topic=exclude_topic,
                                   normaliser=entity_normaliser)
            finally:
                if entity_normaliser is not None:
                    it = {**it, "entity_normaliser_fired": entity_normaliser.end_item()}
            executed_ok += 1
            readable = [kg.id_to_entity[rid] for rid in results]
            success_items.append({**it, "ops": [str(o) for o in ops], "kg_results": readable,
                                  "repaired_steps": repaired})
        except KeyError as exc:
            exec_fail += 1
            exec_fail_reasons["entity_not_in_kb"] += 1
            exec_fail_items.append(
                {**it, "ops": [str(o) for o in ops], "error_reason": f"entity_not_in_kb: {exc}"}
            )
        except EmptyResultError as exc:
            exec_fail += 1
            exec_fail_reasons["empty_result"] += 1
            exec_fail_items.append(
                {**it, "ops": [str(o) for o in ops], "error_reason": f"empty_result: {exc}"}
            )
        except KGExecutionError as exc:
            exec_fail += 1
            exec_fail_reasons["bad_reference_or_plan"] += 1
            exec_fail_items.append(
                {**it, "ops": [str(o) for o in ops], "error_reason": f"bad_reference_or_plan: {exc}"}
            )
        except Exception as exc:
            exec_fail += 1
            exec_fail_reasons["exec_error_other"] += 1
            exec_fail_items.append(
                {**it, "ops": [str(o) for o in ops], "error_reason": f"exec_error_other: {exc}"}
            )

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for name, payload in (
            ("success.json", success_items),
            ("compile_fail.json", compile_fail_items),
            ("exec_fail.json", exec_fail_items),
        ):
            (out_path / name).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(f"\nSaved error analysis files to: {out_path}")

    return DecompositionMetrics(
        total=len(items),
        compiled_ok=compiled_ok,
        executed_ok=executed_ok,
        compile_fail=compile_fail,
        exec_fail=exec_fail,
        compile_fail_reasons=compile_fail_reasons,
        exec_fail_reasons=exec_fail_reasons,
        compile_mode="strict" if strict else "lenient",
        repaired_items=repaired_items,
        entity_normaliser=entity_normaliser.summary() if entity_normaliser is not None else None,
        step_fallback=step_fallback.summary() if step_fallback is not None else None,
    )


def compile_strict(cfg: Dict[str, Any]) -> bool:
    """Read ``compile_mode`` ('strict' | 'lenient') from a kg-eval config; anything else refuses."""
    mode = require(cfg, "compile_mode")
    if mode not in ("strict", "lenient"):
        raise SystemExit(f"compile_mode must be 'strict' or 'lenient', got {mode!r}")
    return mode == "strict"


def print_metrics(m: DecompositionMetrics) -> None:
    if m.total == 0:
        print("No items.")
        return
    print("\n" + "=" * 40)
    print("   DECOMPOSITION EXECUTION METRICS")
    print("=" * 40)
    print(f"Total Questions:  {m.total}")
    print(f"Compiled OK:      {m.compiled_ok} ({m.compiled_ok / m.total:.2%})")
    print(f"Executed OK:      {m.executed_ok} ({m.executed_ok / m.total:.2%})")
    print(f"Compile fail:     {m.compile_fail} ({m.compile_fail / m.total:.2%})")
    print(f"Exec fail:        {m.exec_fail} ({m.exec_fail / m.total:.2%})")
    print("\nCompile fail reasons:")
    for k, v in m.compile_fail_reasons.most_common():
        print(f"  - {k}: {v}")
    print("\nExec fail reasons:")
    for k, v in m.exec_fail_reasons.most_common():
        print(f"  - {k}: {v}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="metaqa_kg_eval.json")
    p.add_argument("--predictions", type=Path, required=True, help="Decomposer results.json")
    p.add_argument("--kb", type=Path, default=None, help="Override the kb path from config.")
    p.add_argument("--max-items", type=int, default=None, help="Override the config row cap.")
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Override the run directory (default: <predictions parent>/analysis).",
    )
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    paths_cfg = load_paths(require(cfg, "paths_config"))

    seed = args.seed if args.seed is not None else int(require(cfg, "seed"))
    seeded = set_global_seed(seed)
    max_items = args.max_items if args.max_items is not None else require(cfg, "max_items")

    kb_path = args.kb or resolve_path(
        require(paths_cfg, "datasets." + require(cfg, "kb_key")),
        Path(paths_cfg["data_root_resolved"]),
    )
    if not args.predictions.exists():
        raise SystemExit(f"predictions not found: {args.predictions}")

    if args.run_dir is not None:
        run_dir = args.run_dir
    elif args.predictions.parent.is_dir():
        run_dir = args.predictions.parent / "analysis"
    else:
        run_dir = runs_path(paths_cfg, require(cfg, "run_subdir"))
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading KG from {kb_path} ...")
    kg = build_metaqa_kg(kb_path)

    print(f"Evaluating decompositions in {args.predictions} ...")
    metrics_obj = evaluate_decomposition_rate(
        kg,
        args.predictions,
        max_items=int(max_items) if max_items is not None else None,
        output_dir=run_dir if require(cfg, "write_error_analysis") else None,
        exclude_topic=bool(require(cfg, "exclude_topic_after_first_step")),
        strict=compile_strict(cfg),
    )
    print_metrics(metrics_obj)

    metrics = {
        "script": Path(__file__).name,
        "created_utc": now_iso(),
        "seed": seed,
        "seeded": seeded,
        "predictions_path": str(args.predictions.resolve()),
        "kb_path": str(Path(kb_path).resolve()),
        "kg_entities": len(kg.id_to_entity),
        "kg_triples": len(kg.triples),
        **metrics_obj.as_dict(),
    }
    snapshot = {
        "script": Path(__file__).name,
        "created_utc": now_iso(),
        "config_path": cfg.get("_config_path"),
        "predictions": str(args.predictions),
        "kb": str(kb_path),
        "max_items": max_items,
        "run_dir": str(run_dir),
        "seed": seed,
        "write_error_analysis": require(cfg, "write_error_analysis"),
        "exclude_topic_after_first_step": require(cfg, "exclude_topic_after_first_step"),
        "compile_mode": require(cfg, "compile_mode"),
    }
    write_run_artifacts(
        run_dir,
        config_snapshot=snapshot,
        metrics=metrics,
        note_title="MetaQA decomposition execution",
        note_lines=[
            f"- Predictions: `{args.predictions}`",
            f"- KB: `{kb_path}` ({len(kg.id_to_entity)} entities, {len(kg.triples)} triples)",
            f"- Items: {metrics_obj.total}",
            f"- Compiled OK: {metrics_obj.compiled_ok} ({metrics['compiled_ok_rate']:.2%})",
            f"- Executed OK: {metrics_obj.executed_ok} ({metrics['executed_ok_rate']:.2%})",
            f"- Compile fail reasons: {dict(metrics_obj.compile_fail_reasons)}",
            f"- Exec fail reasons: {dict(metrics_obj.exec_fail_reasons)}",
        ],
        prefix="kg_eval_",
    )


if __name__ == "__main__":
    main()
