#!/usr/bin/env python3
"""exp-045 (ADR 0051): deterministic entity-string normaliser for MetaQA KB lookup.

Applied by ``scripts/evaluate_decompositions.py`` only when a kg-eval config names
``entity_normaliser_config``; without it every lookup is exactly the exp-039 one. It never reads a
gold answer or the question: its inputs are the entity string a compiled step names, the relation
the step asks for, which side of the bipartite KB the string must be on, and the KB's own entity
spellings.

A lookup first tries what the unchanged executor tries (the string as written, then with a
trailing "?" restored). Only when that does not resolve - or, for a has_tags value, before it,
see ``tags_lowercase`` - are the rules' candidate strings tried, in this order:

- ``tags_lowercase``: a VALUE looked up for the has_tags relation is lowercased first. Every
  has_tags object in kb.txt is lowercase (0 of them contain an upper-case letter), so a tag
  value spelled with capitals ("Laurence Olivier") is either no KB entity or another entity
  (the person) with no has_tags edge; the lowercased string is the tag. A string that is
  already lowercase is unchanged, so an item that resolved before cannot change.
- ``strip_type_prefix``: a leading type phrase from the configured list ("the novel ") is
  removed ("the novel Child of God" -> "Child of God").
- ``casefold_unique``: a candidate that matches no KB entity exactly is matched ignoring case,
  only when exactly one KB entity has that case-folded spelling ("the night of the hunter" ->
  "The Night of the Hunter"); an ambiguous fold is not resolved.

The rule list and its parameters live in ``configs/metaqa_entity_normaliser.json``; they were
written from exp-043 dev-split items only and frozen (ADR 0051).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

KNOWN_RULES = ("tags_lowercase", "strip_type_prefix", "casefold_unique")


class EntityNormaliser:
    """Candidate spellings for a KB lookup, plus a per-item record of the rules that resolved one."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        rules = cfg.get("rules")
        if not isinstance(rules, list) or not rules:
            raise SystemExit("entity normaliser config: 'rules' must be a non-empty list")
        self.rule_ids: List[str] = []
        self.prefixes: List[str] = []
        for rule in rules:
            rid = rule.get("id") if isinstance(rule, dict) else None
            if rid not in KNOWN_RULES:
                raise SystemExit(f"entity normaliser config: unknown rule {rid!r}; known {list(KNOWN_RULES)}")
            if rid in self.rule_ids:
                raise SystemExit(f"entity normaliser config: rule {rid!r} listed twice")
            self.rule_ids.append(rid)
            if rid == "strip_type_prefix":
                prefixes = rule.get("prefixes")
                if not isinstance(prefixes, list) or not all(isinstance(p, str) and p.strip() for p in prefixes):
                    raise SystemExit("entity normaliser config: strip_type_prefix needs a list of 'prefixes'")
                # longest first, so a longer phrase wins over one of its prefixes
                self.prefixes = sorted({p.strip().lower() + " " for p in prefixes}, key=len, reverse=True)
        self.version = cfg.get("version")
        self._fold_index: Optional[Dict[str, List[str]]] = None
        self._fold_kg_id: Optional[int] = None
        self.fired: List[str] = []          # rules that resolved a lookup in the current item
        self.totals: Counter = Counter()    # items in which each rule resolved at least one lookup

    # ---------------------------------------------------------------- per-item bookkeeping
    def start_item(self) -> None:
        self.fired = []

    def end_item(self) -> List[str]:
        fired = sorted(set(self.fired))
        self.totals.update(fired)
        return fired

    def summary(self) -> Dict[str, Any]:
        return {"rules": list(self.rule_ids), "prefixes": [p.strip() for p in self.prefixes],
                "version": self.version, "items_resolved_by_rule": dict(self.totals)}

    # ---------------------------------------------------------------- candidates
    def _fold(self, kg: Any) -> Dict[str, List[str]]:
        if self._fold_index is None or self._fold_kg_id != id(kg):
            idx: Dict[str, List[str]] = defaultdict(list)
            for name in kg.entity_to_id:
                idx[name.casefold()].append(name)
            self._fold_index, self._fold_kg_id = dict(idx), id(kg)
        return self._fold_index

    def candidates(self, kg: Any, name: str) -> List[Tuple[str, Tuple[str, ...]]]:
        """(candidate string, rules that produced it) to try AFTER the unchanged exact lookup failed."""
        out: List[Tuple[str, Tuple[str, ...]]] = []
        base: List[Tuple[str, Tuple[str, ...]]] = [(name, ())]
        if "strip_type_prefix" in self.rule_ids:
            low = name.lower()
            for p in self.prefixes:
                if low.startswith(p) and len(name) > len(p):
                    stripped = (name[len(p):].strip(), ("strip_type_prefix",))
                    out.append(stripped)
                    base.append(stripped)
                    break
        if "casefold_unique" in self.rule_ids:
            fold = self._fold(kg)
            for cand, rules in base:
                hits = fold.get(cand.casefold(), [])
                if len(hits) == 1 and hits[0] != cand:
                    out.append((hits[0], rules + ("casefold_unique",)))
        return out

    def first_candidates(self, name: str, *, relation: Optional[str], value_side: bool) -> List[Tuple[str, Tuple[str, ...]]]:
        """Candidates tried BEFORE the unchanged exact lookup (only ``tags_lowercase``)."""
        if "tags_lowercase" in self.rule_ids and value_side and relation == "has_tags" and name != name.lower():
            return [(name.lower(), ("tags_lowercase",))]
        return []


def resolve(kg: Any, name: str, exact_lookup: Callable[[Any, str], int],
            normaliser: Optional[EntityNormaliser], *, relation: Optional[str], value_side: bool) -> int:
    """KB id of ``name``: ``exact_lookup`` (the unchanged executor's), with the normaliser around it.

    Without a normaliser this is ``exact_lookup(kg, name)`` and nothing else.
    """
    if normaliser is None:
        return exact_lookup(kg, name)
    for cand, rules in normaliser.first_candidates(name, relation=relation, value_side=value_side):
        try:
            got = exact_lookup(kg, cand)
        except KeyError:
            continue
        normaliser.fired.extend(rules)
        return got
    try:
        return exact_lookup(kg, name)
    except KeyError:
        pass
    for cand, rules in normaliser.candidates(kg, name):
        try:
            got = exact_lookup(kg, cand)
        except KeyError:
            continue
        normaliser.fired.extend(rules)
        return got
    raise KeyError(name)


def load_normaliser(cfg: Dict[str, Any]) -> EntityNormaliser:
    return EntityNormaliser(cfg)


__all__: Sequence[str] = ("EntityNormaliser", "KNOWN_RULES", "load_normaliser", "resolve")
