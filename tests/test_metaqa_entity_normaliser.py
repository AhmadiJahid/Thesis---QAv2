"""exp-045 (ADR 0051): the frozen MetaQA entity normaliser and its config flag.

On a fabricated KB (no MetaQA rows):
1. each frozen rule resolves the case it was written for, and nothing outside the list;
2. with the flag off (no normaliser) every lookup, op chain and dump row is exactly the
   unchanged executor's; with it on, an item that resolved before is unchanged;
3. the entnorm configs differ from exp-039's strict configs in the one key only, and the frozen
   rule list is what ADR 0051 records.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_decompositions import (  # noqa: E402
    build_reverse_index,
    compile_decomposition,
    evaluate_decomposition_rate,
    exec_ops,
)
from kg import build_metaqa_kg  # noqa: E402
from metaqa_entity_normaliser import EntityNormaliser  # noqa: E402

KB = """\
Strange Days|directed_by|Kathryn Bigelow
Strange Days|has_tags|james cameron
The Abyss|directed_by|James Cameron
The Abyss|has_tags|james cameron
Child of God|written_by|Cormac McCarthy
The Road|written_by|Cormac McCarthy
The Night of the Hunter|directed_by|Charles Laughton
A Little Stiff|starred_actors|Caveh Zahedi
Tropico|release_year|2013
Spellbound|has_tags|ingrid bergman
Notorious|starred_actors|Ingrid Bergman
Fold One|directed_by|Sam Case
FOLD ONE|directed_by|Other Person
"""


@pytest.fixture(scope="module")
def kg(tmp_path_factory):
    p = tmp_path_factory.mktemp("kb") / "kb.txt"
    p.write_text(KB, encoding="utf-8")
    return build_metaqa_kg(p)


def _norm() -> EntityNormaliser:
    cfg = json.loads((REPO_ROOT / "configs" / "metaqa_entity_normaliser.json").read_text(encoding="utf-8"))
    return EntityNormaliser(cfg)


def _run(kg, dec: str, normaliser=None):
    ops = compile_decomposition(dec, strict=True)
    if normaliser is not None:
        normaliser.start_item()
    try:
        res = exec_ops(kg, build_reverse_index(kg), ops, exclude_topic=True, normaliser=normaliser)
        return sorted(kg.id_to_entity[i] for i in res)
    finally:
        if normaliser is not None:
            _run.fired = normaliser.end_item()


# ------------------------------------------------------------------ 1. the rules

def test_tags_lowercase(kg) -> None:
    dec = "1. What movies are about James Cameron?"
    with pytest.raises(Exception):          # flag off: the person has no has_tags edge -> empty
        _run(kg, dec)
    n = _norm()
    assert _run(kg, dec, n) == ["Strange Days", "The Abyss"]
    assert _run.fired == ["tags_lowercase"]
    assert _run(kg, "1. What movies are about Ingrid Bergman?", n) == ["Spellbound"]


def test_strip_type_prefix(kg) -> None:
    dec = "1. Who wrote the novel Child of God?\n2. What other movies did [#1] write?"
    with pytest.raises(KeyError):
        _run(kg, dec)
    n = _norm()
    assert _run(kg, dec, n) == ["The Road"]
    assert _run.fired == ["strip_type_prefix"]


def test_casefold_unique_and_ambiguous(kg) -> None:
    n = _norm()
    assert _run(kg, "1. Who directed the night of the hunter?", n) == ["Charles Laughton"]
    assert _run.fired == ["casefold_unique"]
    with pytest.raises(KeyError):           # "fold one" folds to two KB entities: not resolved
        _run(kg, "1. Who directed fold one?", n)


def test_patterns_outside_the_frozen_list_are_not_normalised(kg) -> None:
    n = _norm()
    for dec in ('1. Who starred in the movie "A Little Stiff"?',      # quotes: held-out only
                "1. When was the video game Tropico released?",       # type word not in the list
                "1. When was the documentary Tropico released?"):
        with pytest.raises(KeyError):
            _run(kg, dec, n)


# ------------------------------------------------------------------ 2. flag-off identity

DECS = [
    "1. Who directed Strange Days?",
    "1. What movies are about james cameron?",
    "1. What movies did Cormac McCarthy write?",
    "1. Who wrote The Road?\n2. What other movies did [#1] write?",
    "1. What movies are about James Cameron?",
    "1. Who wrote the novel Child of God?",
    "1. Who directed the night of the hunter?",
    '1. Who starred in the movie "A Little Stiff"?',
    "1. Is this a step?",
]


def _predictions(tmp_path: Path) -> Path:
    rows = [{"question": f"q{i}", "hop_count": 1, "decomposition": d} for i, d in enumerate(DECS)]
    p = tmp_path / "results.json"
    p.write_text(json.dumps(rows), encoding="utf-8")
    return p


def test_flag_off_is_the_unchanged_executor(kg, tmp_path) -> None:
    pred = _predictions(tmp_path)
    off = evaluate_decomposition_rate(kg, pred, output_dir=tmp_path / "off", exclude_topic=True, strict=True)
    assert "entity_normaliser" not in off.as_dict()
    for name in ("success.json", "compile_fail.json", "exec_fail.json"):
        rows = json.loads((tmp_path / "off" / name).read_text(encoding="utf-8"))
        assert all("entity_normaliser_fired" not in r for r in rows)
    on = evaluate_decomposition_rate(kg, pred, output_dir=tmp_path / "on", exclude_topic=True, strict=True,
                                     entity_normaliser=_norm())
    s_off = {r["question"]: r for r in json.loads((tmp_path / "off" / "success.json").read_text(encoding="utf-8"))}
    s_on = {r["question"]: r for r in json.loads((tmp_path / "on" / "success.json").read_text(encoding="utf-8"))}
    # every item that executed without the normaliser executes identically with it
    assert set(s_off) <= set(s_on)
    for q, r in s_off.items():
        assert s_on[q]["kg_results"] == r["kg_results"] and s_on[q]["ops"] == r["ops"]
        assert s_on[q]["entity_normaliser_fired"] == []
    assert on.executed_ok == off.executed_ok + 3      # tags, novel prefix, case fold
    assert on.as_dict()["entity_normaliser"]["items_resolved_by_rule"] == {
        "tags_lowercase": 1, "strip_type_prefix": 1, "casefold_unique": 1}
    assert on.compile_fail == off.compile_fail        # the normaliser never touches compilation


# ------------------------------------------------------------------ 3. configs

def _cfg(name: str) -> dict:
    return json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_entnorm_configs_differ_in_one_key() -> None:
    strip = lambda d, extra: {k: v for k, v in d.items() if not k.startswith("_") and k not in extra}  # noqa: E731
    assert strip(_cfg("metaqa_kg_eval.json"), ()) == strip(_cfg("metaqa_kg_eval_entnorm.json"), ("entity_normaliser_config",))
    assert "entity_normaliser_config" not in _cfg("metaqa_kg_eval.json")
    a, b = _cfg("metaqa_compile_execute_eval250.json"), _cfg("metaqa_compile_execute_eval250_entnorm.json")
    assert strip(a, ("kg_eval_config",)) == strip(b, ("kg_eval_config",))
    assert a["kg_eval_config"] == "metaqa_kg_eval.json" and b["kg_eval_config"] == "metaqa_kg_eval_entnorm.json"
    assert _cfg("metaqa_kg_eval_entnorm.json")["compile_mode"] == "strict"


def test_frozen_rule_list() -> None:
    cfg = _cfg("metaqa_entity_normaliser.json")
    assert cfg["version"] == "exp045-v1"
    assert [r["id"] for r in cfg["rules"]] == ["tags_lowercase", "strip_type_prefix", "casefold_unique"]
    assert cfg["rules"][1]["prefixes"] == ["the novel"]


def test_bad_config_refused() -> None:
    for bad in ({}, {"rules": []}, {"rules": [{"id": "strip_quotes"}]},
                {"rules": [{"id": "strip_type_prefix"}]}, {"rules": [{"id": "tags_lowercase"}, {"id": "tags_lowercase"}]}):
        with pytest.raises(SystemExit):
            EntityNormaliser(bad)
