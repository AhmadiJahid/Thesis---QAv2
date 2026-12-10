#!/usr/bin/env python3
"""exp-043 (ADR 0049): mechanical, gold-blind repair of MetaQA decomposition TEXT.

A post-hoc layer IN FRONT OF the exp-039 compiler. It rewrites the text of a stored
decomposition into wording that ``scripts/evaluate_decompositions.py`` already compiles, and
then the unchanged compiler (strict mode) and the unchanged executor run on the rewritten text.
Nothing in the compiler, the executor or the scorer changes, so every exp-039 number stays
reproducible and the strict exp-039 result stays the headline.

Every rule reads only the decomposition's own text and the KB schema (MetaQA's nine relations
and, for the ``>>`` form, which side of the bipartite KB a named entity is on). No rule reads a
gold answer or the question. The rules were written by reading the compile-failure step text of
the exp-043 dev split only (``experiments/exp-043/dev_split.json``); see ADR 0049.

Repair classes (each rule that changes the text records its class):

- ``format``: scaffold labels the model continued into ("Answer:", "Task:", ...) are cut, as
  ADR 0039 does for MuSiQue; empty step lines are dropped; a bare ``#k`` and "[result of step k]"
  become ``[#k]``; a non-placeholder name in square brackets loses the brackets.
- ``noop_step``: a step that only names an entity ("Who is X?", "What film is M?", "Who is
  [#2]?", "What is the title of the movie?") maps to no KB relation. It is dropped and a later
  ``[#k]`` that referenced it is replaced by the entity it named; later references renumber.
- ``implicit_ref``: "those films" / "these movies" in a step with no placeholder refers to the
  previous step and becomes ``[#k-1]``.
- ``musique_arrow``: the MuSiQue label form ``S >> P`` (what the MuSiQue-trained adapters emit).
  P, a Wikidata-style property label, maps to a MetaQA relation by keyword (``ARROW_RELATIONS``);
  an unmapped label (instance of, followed by, filmography, work, ...) is left as it is and still
  fails. The form carries no direction in its wording, so the direction is the only one the
  bipartite KB admits: a named S that is a movie (a subject in kb.txt) gives its values, any
  other named S gives the movies having S as that value; for ``#k >> P`` the projection wording
  is used when step k produces movies and the reverse wording when it produces values (the
  unchanged strict compiler decides which one type-checks).
- ``relation_synonym``: a relation word the compiler's keyword list lacks becomes one it has
  ("stars in" -> "starred in", "co-wrote" -> "wrote", "come out" -> "released", "can be described
  by" -> "are about", "sort of film" -> "genre", ...).
- ``template``: a natural wording no compiler template covers ("Which films did X direct?",
  "Which films were written by X?", "Who is listed as the screenwriter for [#1]?", "What are the
  main languages in [#1]?", "When did [#2] release?", ...) is rewritten to the compiler's own
  wording for the same relation and direction (``FWD`` / ``REV`` below).

Not repaired, by design: wrong hop counts, wrong order, wrong entities, wrong relations, steps
that restate the whole question, yes/no and "for each" steps, ``[#0]`` references, and a step
whose relation is unstated. Those are reasoning errors or under-specified steps.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_decompositions import (  # noqa: E402
    REL_RULES,
    STEP_PREFIX_RX,
    TypeMismatchError,
    compile_decomposition,
)

REPAIR_CLASSES = ("format", "noop_step", "implicit_ref", "musique_arrow", "relation_synonym", "template")

# ---------------------------------------------------------------- canonical wordings
# The compiler's own wording for each (relation, direction). ``{x}`` is a movie name, a value
# name or ``[#k]``. Each was checked to compile to the intended op in strict mode
# (tests/test_metaqa_compile_repair.py). A missing entry (e.g. a named genre -> movies) has no
# compiler template; such a step is left unrepaired.
FWD = {  # movie (or [#k] holding movies) -> values
    "directed_by": "Who directed {x}?",
    "written_by": "Who wrote {x}?",
    "starred_actors": "Who starred in {x}?",
    "has_genre": "What genre is {x}?",
    "release_year": "When was {x} released?",
    "in_language": "What language is {x} in?",
    "has_tags": "What are the tags of {x}?",
}
REV_NAMED = {  # a named value -> movies
    "directed_by": "What movies did {x} direct?",
    "written_by": "What movies did {x} write?",
    "starred_actors": "What movies did {x} star in?",
    "has_tags": "What movies are about {x}?",
}
REV_REF = {  # [#k] holding values -> movies
    "directed_by": "What movies did {x} direct?",
    "written_by": "What movies did {x} write?",
    "starred_actors": "What movies did {x} star in?",
    "has_genre": "What movies have the genre {x}?",
    "release_year": "What movies were released in {x}?",
    "in_language": "What movies are in the language {x}?",
    "has_tags": "What movies have the tags {x}?",
}

PH_RX = re.compile(r"\[#(\d+)\]")
IS_REF_RX = re.compile(r"^\[#\d+\]$")


def fwd(rel: str, x: str) -> Optional[str]:
    return FWD.get(rel, "").format(x=x) or None


def rev(rel: str, x: str) -> Optional[str]:
    table = REV_REF if IS_REF_RX.match(x.strip()) else REV_NAMED
    return table.get(rel, "").format(x=x) or None


# ---------------------------------------------------------------- relation words
# Wikidata-style property labels (the ``>>`` form) -> MetaQA relation, by keyword, first match.
ARROW_RELATIONS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(cast member|cast|actors?|actress|starring|stars?|performer|present in work|voice actor)\b", re.I), "starred_actors"),
    # language before writers: "languages spoken, written or signed" is a language label
    (re.compile(r"\blanguages?\b", re.I), "in_language"),
    (re.compile(r"\b(director|directors|directed|film director)\b", re.I), "directed_by"),
    (re.compile(r"\b(screenwriters?|writers?|co-writers?|authors?|screen ?plays?|written|scriptwriters?)\b", re.I), "written_by"),
    (re.compile(r"\bgenres?\b", re.I), "has_genre"),
    (re.compile(r"\b(publication date|release date|release year|date of release|original release date|year)\b", re.I), "release_year"),
    (re.compile(r"\b(main subject|about|tags?|keywords?)\b", re.I), "has_tags"),
]

# Natural-language relation words used by the template rules (verb or noun -> relation).
_WORD_REL = [
    (re.compile(r"^(star|stars|starred|act|acts|acted|appear|appears|appeared|feature|features|featured|"
                r"actors?|cast|cast members?|stars?|play|played|plays)$", re.I), "starred_actors"),
    (re.compile(r"^(co-?)?(direct|directs|directed|director|directors)$", re.I), "directed_by"),
    (re.compile(r"^(co-?)?(write|writes|wrote|written|writer|writers|screenwriter|screenwriters|scriptwriter|scriptwriters)$", re.I), "written_by"),
    (re.compile(r"^(genre|genres|type|types)$", re.I), "has_genre"),
    (re.compile(r"^(language|languages)$", re.I), "in_language"),
    (re.compile(r"^(release dates?|release years?|years? of release)$", re.I), "release_year"),
    (re.compile(r"^(tags?)$", re.I), "has_tags"),
]


def word_rel(word: str) -> Optional[str]:
    w = re.sub(r"\s+", " ", word.strip())
    for rx, rel in _WORD_REL:
        if rx.match(w):
            return rel
    return None


def names_relation(text: str) -> bool:
    """True when the compiler's own keyword list finds a relation in the text."""
    return any(rx.search(text) for rx, _ in REL_RULES)


# ---------------------------------------------------------------- step helpers
def split_steps(decomposition: str) -> List[str]:
    return [STEP_PREFIX_RX.sub("", ln).strip().replace("’", "'")
            for ln in decomposition.split("\n") if ln.strip()]


def join_steps(steps: Sequence[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1))


def _q(s: str) -> str:
    return s.strip().rstrip("?").strip()


# ---------------------------------------------------------------- format
SCAFFOLD_RX = re.compile(r"^\s*(?:\d+\.\s*)?(answer|task|question|note|explanation|output|example)\s*:", re.I)
BARE_REF_RX = re.compile(r"(?<![\[\w])#(\d+)\b(?!\])")
RESULT_OF_RX = re.compile(r"[\[(]\s*(?:the\s+)?(?:result|answer|output)s?\s+(?:of|from)\s+step\s+(\d+)\s*[\])]", re.I)
BRACKET_NAME_RX = re.compile(r"\[(?!#)([^\[\]]+)\]")


def repair_format(decomposition: str) -> Tuple[List[str], bool]:
    lines = decomposition.split("\n")
    kept: List[str] = []
    for ln in lines:
        if SCAFFOLD_RX.match(ln) and kept:
            break
        kept.append(ln)
    steps = []
    for s in split_steps("\n".join(kept)):
        s2 = RESULT_OF_RX.sub(lambda m: f"[#{m.group(1)}]", s)
        s2 = BARE_REF_RX.sub(lambda m: f"[#{m.group(1)}]", s2)
        s2 = BRACKET_NAME_RX.sub(lambda m: m.group(1), s2)
        s2 = re.sub(r"\s+\?$", "?", s2)
        if not re.sub(r"[\d.\s]", "", s2):
            continue  # an empty step line ("10.")
        steps.append(s2)
    changed = steps != split_steps(decomposition)
    return steps, changed


# ---------------------------------------------------------------- no-op steps
_NOOP_RXS = [
    re.compile(r"^who\s+(?:is|was)\s+(?P<e>\[#\d+\])\s*\??$", re.I),
    re.compile(r"^(?:what|which)\s+(?:film|movie)\s+is\s+(?P<e>[^\[\]]+?)\s*\??$", re.I),
    re.compile(r"^what\s+is\s+the\s+(?:title|name)\s+of\s+(?:the\s+)?(?:film|movie)(?:\s+(?P<e>[^\[\]]+?))?\s*\??$", re.I),
    # A named entity must start like a name (capital, digit or quote), so "who was in dark
    # passage with ..." (a garbled question, not an identity step) is not taken for one.
    re.compile(r"^[Ww]ho\s+(?:is|was)\s+(?P<e>(?!the\b)[A-Z0-9\"'][^\[\]]*?)\s*\??$"),
]


def _noop_entity(step: str) -> Tuple[bool, Optional[str]]:
    """(is a no-op identity step, the entity it names or None)."""
    for rx in _NOOP_RXS:
        m = rx.match(step)
        if m:
            e = (m.group("e") or "").strip() or None
            if e is not None and not IS_REF_RX.match(e) and names_relation(e):
                return False, None
            return True, e
    return False, None


def _renumber(steps: List[str], drop: int, entity: Optional[str]) -> Optional[List[str]]:
    """Drop step ``drop`` (1-based); [#drop] -> entity; [#j>drop] -> [#j-1]. None if a later
    step references the dropped step and it named no entity."""
    out = []
    for i, s in enumerate(steps, start=1):
        if i == drop:
            continue
        if i > drop and f"[#{drop}]" in s and entity is None:
            return None

        def sub(m: "re.Match[str]") -> str:
            k = int(m.group(1))
            if k == drop:
                return entity  # type: ignore[return-value]
            return f"[#{k - 1}]" if k > drop else m.group(0)
        out.append(PH_RX.sub(sub, s) if i > drop else s)
    return out


def repair_noop(steps: List[str]) -> Tuple[List[str], bool]:
    changed = False
    i = 1
    while i <= len(steps) and len(steps) > 1:
        is_noop, ent = _noop_entity(steps[i - 1])
        if is_noop:
            new = _renumber(steps, i, ent)
            if new is not None and new:
                steps, changed = new, True
                continue
        i += 1
    return steps, changed


# ---------------------------------------------------------------- implicit references
IMPLICIT_RX = re.compile(
    r"\b(?:each\s+of\s+|all\s+(?:of\s+)?|any\s+of\s+)?(?:those|these|the\s+above|the\s+said)\s+(?:films?|movies?)\b", re.I)


def repair_implicit(steps: List[str]) -> Tuple[List[str], bool]:
    out, changed = [], False
    for i, s in enumerate(steps, start=1):
        if i > 1 and not PH_RX.search(s) and IMPLICIT_RX.search(s):
            s = IMPLICIT_RX.sub(f"[#{i - 1}]", s, count=1)
            changed = True
        out.append(s)
    return out, changed


# ---------------------------------------------------------------- relation synonyms
_SYNONYMS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bstars\s+in\b", re.I), "starred in"),
    (re.compile(r"\bacts\s+in\b", re.I), "acted in"),
    (re.compile(r"\bappears\s+in\b", re.I), "appeared in"),
    (re.compile(r"\bco-?directed\b", re.I), "directed"),
    (re.compile(r"\bco-?direct\b", re.I), "direct"),
    (re.compile(r"\bco-?wrote\b", re.I), "wrote"),
    (re.compile(r"\bco-?write\b", re.I), "write"),
    (re.compile(r"\bco-?written\b", re.I), "written"),
    (re.compile(r"\b(?:come|came)\s+out\b", re.I), "released"),
    (re.compile(r"\brelease\b(?!\s+(?:dates?|years?))", re.I), "released"),
    (re.compile(r"\b(?:can|could)\s+be\s+described\s+by\b", re.I), "are about"),
    (re.compile(r"\bare\s+described\s+by\b", re.I), "are about"),
    (re.compile(r"\b(?:sort|kind|type)\s+of\s+(?:film|movie)s?\b", re.I), "genre"),
]


def repair_synonyms(steps: List[str]) -> Tuple[List[str], bool]:
    out, changed = [], False
    for s in steps:
        s2 = s
        for rx, rep in _SYNONYMS:
            s2 = rx.sub(rep, s2)
        changed |= s2 != s
        out.append(s2)
    return out, changed


# ---------------------------------------------------------------- templates
_MOVIES = r"(?:film|films|movie|movies)"
_X = r"(?P<x>.+?)"
_END = r"\s*[?.]?$"

# (regex, direction, relation-or-None) - with None the relation comes from the named group v/n.
_TEMPLATES: List[Tuple[re.Pattern, str, Optional[str]]] = [
    # X -> movies
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?:did|does|do|has|have|had)\s+" + _X +
                r"\s+(?:also\s+)?(?P<v>star|starred|act|acted|appear|appeared|feature|featured|direct|directed|write|wrote|written)\b.*$", re.I),
     "rev", None),
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?:were|are|was|is|have\s+been|has\s+been)\s+"
                r"(?P<v>directed|written|starred|acted)\s+(?:in\s+)?by\s+" + _X + _END, re.I), "rev", None),
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?P<v>star|stars|starred|feature|features|featured)\s+" + _X + _END, re.I),
     "rev", None),
    (re.compile(r"^what\s+(?:did|does|has)\s+" + _X + r"\s+(?P<v>direct|directed|write|wrote|written|"
                r"star|starred|act|acted|appear|appeared)(?:\s+in)?" + _END, re.I), "rev", None),
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?:was|were|is)\s+" + _X +
                r"\s+an?\s+(?P<v>writer|screenwriter|director|actor)\s+(?:on|of|in|for)" + _END, re.I), "rev", None),
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?:are|is)\s+about\s+" + _X + _END, re.I), "rev", "has_tags"),
    (re.compile(r"^(?:what|which)\s+(?:is|are)\s+(?:an?\s+|the\s+|some\s+)?" + _MOVIES + r"\s+(?:that\s+)?(?:(?:was|were)\s+)?"
                r"(?P<v>directed|written|starred)\s+by\s+" + _X + _END, re.I), "rev", None),
    (re.compile(r"^(?P<x>\[#\d+\])\s+(?:also\s+)?(?P<v>appeared|acted|starred)\s+in\s+"
                r"(?:which|what)\s+(?:other\s+)?" + _MOVIES + _END, re.I), "rev", None),
    (re.compile(r"^(?P<x>\[#\d+\])\s+(?:is\s+|was\s+)?(?:also\s+)?(?:the\s+)?(?P<v>directed|wrote|director|writer|screenwriter)"
                r"(?:\s+of)?\s+(?:which|what)\s+(?:other\s+)?" + _MOVIES + _END, re.I), "rev", None),
    (re.compile(r"^(?:which|what)\s+" + _MOVIES + r"\s+(?:is|was|are|were|has\s+been)\s+" + _X + r"\s+in" + _END, re.I),
     "rev", "starred_actors"),
    (re.compile(r"^(?:what|which)\s+(?:is|are|was|were)\s+the\s+(?:names?|titles?)\s+of\s+the\s+" + _MOVIES + r"\s+" + _X +
                r"\s+(?P<v>starred|acted|appeared|directed|wrote|written)(?:\s+in)?" + _END, re.I), "rev", None),
    # movie -> values
    (re.compile(r"^who\s+(?P<v>starred|acted|appeared|played|performed)\s+in\s+" + _X + _END, re.I), "fwd", None),
    (re.compile(r"^who\s+(?P<v>directed)\s+" + _X + _END, re.I), "fwd", None),
    (re.compile(r"^who\s+(?P<v>wrote|has\s+written)\s+(?:the\s+(?:script|screenplay|story)\s+(?:for|of)\s+)?" + _X + _END, re.I),
     "fwd", "written_by"),
    (re.compile(r"^(?:which|what)\s+(?P<v>actors?|cast(?:\s+members?)?|stars|people)\s+(?:starred|acted|appeared|played|"
                r"are|were|was|is)\s+in\s+" + _X + _END, re.I), "fwd", "starred_actors"),
    (re.compile(r"^who\s+(?:is|was|are|were)\s+(?:listed\s+as\s+)?(?:the\s+)?(?:main\s+)?"
                r"(?P<v>director|directors|writer|writers|screenwriter|screenwriters|scriptwriter|actors?|cast|"
                r"cast\s+members?|stars)\s+(?:of|for|on|in)\s+" + _X + _END, re.I), "fwd", None),
    (re.compile(r"^who\s+(?:is|was|were|are)\s+" + _X + r"\s+(?P<v>directed|written)\s+by" + _END, re.I), "fwd", None),
    (re.compile(r"^(?:what|which)\s+(?:is|are|was|were)\s+the\s+(?:main\s+|primary\s+|original\s+|spoken\s+)?"
                r"(?P<v>genres?|languages?|release\s+dates?|release\s+years?|tags?)\s+(?:of|for|in|spoken\s+in)\s+" + _X + _END, re.I),
     "fwd", None),
    (re.compile(r"^(?:what|which)\s+(?P<v>genres?|types?)\s+(?:do|does|did)\s+" + _X +
                r"\s+(?:fall\s+under|fall\s+into|belong\s+to|have)" + _END, re.I), "fwd", None),
    (re.compile(r"^(?:what|which)\s+(?:is|are|was|were)\s+the\s+genre\s+(?:of|for)\s+" + _X + _END, re.I), "fwd", "has_genre"),
    (re.compile(r"^(?:what|which)\s+genres?\s+(?:is|are|was|were)\s+" + _X + r"(?:\s+in)?" + _END, re.I), "fwd", "has_genre"),
    (re.compile(r"^(?:when|what\s+years?|which\s+years?|in\s+what\s+years?)\s+(?:was|were|did|is|are)\s+" + _X +
                r"\s+(?:first\s+)?released" + _END, re.I), "fwd", "release_year"),
    (re.compile(r"^(?:in\s+)?(?:what|which)\s+languages?\s+(?:is|are|was|were)\s+" + _X + r"(?:\s+in)?(?:\s+spoken)?" + _END, re.I),
     "fwd", "in_language"),
    (re.compile(r"^what\s+is\s+" + _X + r"\s+about" + _END, re.I), "fwd", "has_tags"),
    (re.compile(r"^(?:what|which)\s+(?:words|terms|tags|keywords)\s+(?:describe|describes|are\s+applicable\s+to|apply\s+to)\s+"
                r"(?:what\s+)?" + _X + r"(?:\s+is\s+about)?" + _END, re.I), "fwd", "has_tags"),
    (re.compile(r"^(?:can\s+you\s+)?(?:give|provide|list)\s+(?:me\s+)?a\s+few\s+words\s+describing\s+(?:what\s+)?" + _X +
                r"(?:\s+is\s+about)?" + _END, re.I), "fwd", "has_tags"),
]


def _template_step(step: str) -> Optional[str]:
    for rx, direction, rel in _TEMPLATES:
        m = rx.match(step)
        if not m:
            continue
        r = rel or word_rel(m.group("v"))
        if r is None:
            continue
        x = _q(m.group("x"))
        new = fwd(r, x) if direction == "fwd" else rev(r, x)
        if new is not None and new != step:
            return new
        return None
    return None


# "What (other) films share directors with M?" right after a step that asked for M's directors:
# the movies having [#k-1] as that value (the same op as "What other films did [#k-1] direct?").
# Without such a previous step the phrase is a two-hop step on its own and is NOT repaired (that
# would add a step, i.e. change the hop count).
SHARE_RX = re.compile(
    r"^(?:what|which)\s+(?:other\s+)?" + _MOVIES + r"\s+(?:also\s+)?(?:share|shares|have|has)\s+(?:the\s+same\s+|common\s+)?"
    r"(?P<v>directors?|writers?|screenwriters?|actors?|stars|cast(?:\s+members?)?)\s+(?:with|as)\s+"
    r"(?:the\s+(?:film|movie)s?\s+)?" + _X + _END, re.I)


def _share_step(step: str, prev: Optional[str], k_prev: int) -> Optional[str]:
    m = SHARE_RX.match(step)
    if not m or prev is None:
        return None
    rel = word_rel(m.group("v"))
    x = _q(m.group("x"))
    prev_tpl = _template_step(prev) or prev
    if rel is None or prev_tpl != fwd(rel, x) and prev_tpl != fwd(rel, "the film " + x) and prev_tpl != fwd(rel, "the movie " + x):
        return None
    return rev(rel, f"[#{k_prev}]")


def repair_templates(steps: List[str]) -> Tuple[List[str], bool]:
    out, changed = [], False
    for i, s in enumerate(steps):
        new = _share_step(s, out[i - 1] if i else None, i) or _template_step(s)
        if new is not None:
            out.append(new)
            changed = True
        else:
            out.append(s)
    return out, changed


# ---------------------------------------------------------------- the >> form
ARROW_RX = re.compile(r"^(?P<s>[^>]+?)\s*>>\s*(?P<p>[^>]+?)\s*[?.]?$")
_MOVIE_PFX_RX = re.compile(r"^(?:the\s+)?(?:film|movie)\s+", re.I)


def arrow_relation(label: str) -> Optional[str]:
    for rx, rel in ARROW_RELATIONS:
        if rx.search(label):
            return rel
    return None


def _is_movie(name: str, movies: Set[str]) -> bool:
    for n in (name, _MOVIE_PFX_RX.sub("", name)):
        if n in movies or n + "?" in movies:
            return True
    return False


def _compiles_strict(steps: Sequence[str]) -> Optional[str]:
    """None if the steps compile in strict mode, else the error class name."""
    try:
        compile_decomposition(join_steps(steps), strict=True)
        return None
    except TypeMismatchError:
        return "type_mismatch"
    except Exception as exc:  # unsupported template / cannot infer relation
        return type(exc).__name__


def repair_arrows(steps: List[str], movies: Set[str],
                  reversed_refs: Optional[List[int]] = None) -> Tuple[List[str], bool]:
    """``reversed_refs`` (when given) collects the 1-based steps where ``[#k] >> P`` took the
    reverse wording because [#k] holds values: the readings a sensitivity analysis can drop."""
    if reversed_refs is None:
        reversed_refs = []
    out: List[str] = []
    changed = False
    for s in steps:
        m = ARROW_RX.match(s)
        rel = arrow_relation(m.group("p")) if m else None
        if not m or rel is None:
            out.append(s)
            continue
        subj = m.group("s").strip()
        if IS_REF_RX.match(subj):
            proj, back = fwd(rel, subj), rev(rel, subj)
            cand = proj
            if proj is not None and back is not None and _compiles_strict(out + [proj]) == "type_mismatch":
                cand = back
                reversed_refs.append(len(out) + 1)
            new = cand
        elif _is_movie(subj, movies) or rel not in REV_NAMED:
            new = fwd(rel, subj)
        else:
            new = rev(rel, subj)
        if new is None:
            out.append(s)
            continue
        out.append(new)
        changed = True
    return out, changed


# ---------------------------------------------------------------- driver
def repair_decomposition(decomposition: str, movies: Set[str],
                         reversed_refs: Optional[List[int]] = None) -> Tuple[str, List[str]]:
    """Return (repaired decomposition, classes of the rules that changed it), in rule order.

    The input text is returned unchanged (and no class) when no rule applies. ``reversed_refs``
    (when given) collects the steps where a ``[#k] >> P`` step took the reverse wording.
    """
    fired: List[str] = []
    steps, ch = repair_format(decomposition)
    if ch:
        fired.append("format")
    for name, fn in (("noop_step", repair_noop), ("implicit_ref", repair_implicit)):
        steps, ch = fn(steps)
        if ch:
            fired.append(name)
    steps, ch = repair_arrows(steps, movies, reversed_refs)
    if ch:
        fired.append("musique_arrow")
    for name, fn in (("relation_synonym", repair_synonyms), ("template", repair_templates)):
        steps, ch = fn(steps)
        if ch:
            fired.append(name)
    # A no-op step can surface only after an arrow/template rewrite ("Who is [#1]?" after an
    # arrow step); one more pass, recorded under the same class.
    steps, ch = repair_noop(steps)
    if ch and "noop_step" not in fired:
        fired.append("noop_step")
    if not fired:
        return decomposition, []
    return join_steps(steps), fired


def kb_movies(kg) -> Set[str]:
    """Names that are movies in the bipartite MetaQA KB: every triple's subject."""
    return {kg.id_to_entity[sid] for sid in kg.out_adj}
