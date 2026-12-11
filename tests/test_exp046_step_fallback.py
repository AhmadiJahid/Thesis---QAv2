"""exp-046 (ADR 0052): compile fallbacks T (train-derived templates) and R (relation classifier).

On a fabricated KB (no MetaQA rows) and a stub encoder (no torch, no weights):
1. flag off: ``compile_decomposition`` / ``evaluate_decomposition_rate`` without a fallback behave
   exactly as before (same ops, same failure classes, same dump rows, no new keys); the six flag
   configs differ from their base configs only in the added keys;
2. flag on: a step the template compiler parses is never offered to the fallback, so an item that
   compiled before compiles to the same ops; T and R compile what they are built for; strict
   type checking still applies to a placeholder step whose relation came from the fallback;
3. labels: KB-derived (relation, direction) labels from the gold-path logic (unambiguous,
   ambiguous, none); a train line whose text equals an eval question is dropped; the held-out
   split is seeded;
4. freeze / leakage: the committed T config came from the train file only, and the R config pins
   its head file's sha256 (checked when the head is present).
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_decompositions import (  # noqa: E402
    TypeMismatchError,
    build_reverse_index,
    compile_decomposition,
    evaluate_decomposition_rate,
    exec_ops,
)
from exp046_build_step_models import build_label_rows, build_templates, derive_labels, pattern_of  # noqa: E402
from kg import build_metaqa_kg  # noqa: E402
from metaqa_gold_path_check import PathOracle  # noqa: E402
from metaqa_step_fallback import (  # noqa: E402
    KBMentions, RelationClassifier, StepFallback, StepTemplates, norm_step, sha256_file,
)

KB = """\
Disraeli|has_genre|Drama
Disraeli|directed_by|Alfred E. Green
Disraeli|written_by|Alfred E. Green
The Vampire Bat|has_tags|vampires
The Vampire Bat|directed_by|Frank R. Strayer
Bat|directed_by|Someone Else
Notorious|starred_actors|Ingrid Bergman
Spellbound|starred_actors|Ingrid Bergman
Spellbound|has_tags|ingrid bergman
"""

TEMPLATES = {"version": "test", "templates": [
    {"pattern": "what film genre is [E]", "relation": "has_genre", "direction": "fwd"},
    {"pattern": "what are some words that describe movie [E]", "relation": "has_tags", "direction": "fwd"},
    {"pattern": "what are some words that describe [E]", "relation": "has_tags", "direction": "fwd"},
    {"pattern": "what does [E] appear in", "relation": "starred_actors", "direction": "rev"},
]}


class StubEncoder:
    """Keyword features in place of e5: [direct-word, [MOVIE], [PERSON], bias]."""

    def encode(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            out.append([float("direct" in low or "helm" in low), float("[movie]" in low), float("[person]" in low), 1.0])
        return np.array(out)


HEAD = {"classes": ["directed_by:fwd", "directed_by:rev", "has_genre:fwd", "starred_actors:rev"],
        "coef": [[5, 3, 0, 0], [5, 0, 3, 0], [0, 3, 0, 0.5], [0, 0, 3, 0]],
        "intercept": [0, 0, 0, 0],
        "encoder": {"model_id": "stub", "revision": "none", "max_length": 8},
        "placeholders": {"fwd": "[MOVIE]", "rev": "[PERSON]"}}


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="qav2-exp046-"))
        (cls.tmp / "kb.txt").write_text(KB, encoding="utf-8")
        cls.kg = build_metaqa_kg(cls.tmp / "kb.txt")
        head = cls.tmp / "head.json"
        head.write_text(json.dumps(HEAD), encoding="utf-8")
        cls.r_cfg = {"head_path": str(head), "head_sha256": sha256_file(head), "min_entity_len": 2,
                     "max_candidates": 8, "entity_choice": "joint_max_prob"}

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def fallback(self, t: bool, r: bool) -> StepFallback:
        fb = StepFallback(StepTemplates(TEMPLATES) if t else None,
                          RelationClassifier(self.r_cfg, encoder=StubEncoder()) if r else None)
        from evaluate_decompositions import StepOp, movie_id, value_entity_id
        kg = self.kg
        fb.bind(kg, build_reverse_index(kg),
                movie_lookup=lambda n, rel: movie_id(kg, StepOp(op="VALUES_OF_MOVIE", relation=rel, movie=n)),
                value_lookup=lambda n, rel: value_entity_id(kg, StepOp(op="MOVIES_WITH_VALUE", relation=rel, entity=n)))
        return fb

    def run_ops(self, ops):
        return sorted(self.kg.id_to_entity[i] for i in exec_ops(self.kg, build_reverse_index(self.kg), ops, exclude_topic=True))


class TestFlagOff(_Case):
    def test_failures_unchanged_without_fallback(self) -> None:
        with self.assertRaises((NotImplementedError, ValueError)):
            compile_decomposition("1. What are some words that describe movie The Vampire Bat?", strict=True)
        with self.assertRaises(NotImplementedError):  # "genre" infers a relation; no template fits
            compile_decomposition("1. What film genre is Disraeli?", strict=True)

    def test_parsed_steps_never_offered(self) -> None:
        class Spy:
            calls = []

            def named_step(self, step):
                self.calls.append(step)
                return None

            def placeholder_relation(self, step, worded_reverse):
                self.calls.append(step)
                return None
        spy = Spy()
        dec = "1. Who directed Disraeli?\n2. What movies did [#1] direct?"
        self.assertEqual(compile_decomposition(dec, strict=True, fallback=spy), compile_decomposition(dec, strict=True))
        self.assertEqual(spy.calls, [])
        # a fallback with no answer leaves the compiler's own failure class
        with self.assertRaises(ValueError):
            compile_decomposition("1. Tell me about Bat", strict=True, fallback=spy)

    def test_dumps_identical_without_fallback_and_no_new_keys(self) -> None:
        items = [{"question": "q1", "hop_count": 1, "decomposition": "1. Who directed Disraeli?"},
                 {"question": "q2", "hop_count": 1, "decomposition": "1. What film genre is Disraeli?"}]
        pred = self.tmp / "pred.json"
        pred.write_text(json.dumps(items), encoding="utf-8")
        a, b = self.tmp / "a", self.tmp / "b"
        m1 = evaluate_decomposition_rate(self.kg, pred, output_dir=a, exclude_topic=True, strict=True)
        m2 = evaluate_decomposition_rate(self.kg, pred, output_dir=b, exclude_topic=True, strict=True, step_fallback=None)
        for f in ("success.json", "compile_fail.json", "exec_fail.json"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())
        self.assertNotIn("step_fallback", m1.as_dict())
        self.assertEqual(m1.as_dict(), m2.as_dict())
        self.assertNotIn("step_fallback", (a / "success.json").read_text(encoding="utf-8"))

    def test_flag_configs_differ_from_base_only_in_added_keys(self) -> None:
        cfgs = REPO_ROOT / "configs"
        for base, tag in (("metaqa_kg_eval.json", ""), ("metaqa_kg_eval_entnorm.json", "entnorm_")):
            b = json.loads((cfgs / base).read_text(encoding="utf-8"))
            for v, added in (("t", {"step_templates_config"}), ("r", {"relation_classifier_config"}),
                             ("tr", {"step_templates_config", "relation_classifier_config"})):
                d = json.loads((cfgs / f"metaqa_kg_eval_{tag}{v}.json").read_text(encoding="utf-8"))
                self.assertEqual(set(d) - set(b), added | {"_exp046_note"})
                self.assertEqual({k: d[k] for k in b}, b)


class TestFlagOn(_Case):
    def test_templates_compile_what_they_cover(self) -> None:
        fb = self.fallback(t=True, r=False)
        ops = compile_decomposition("1. What film genre is Disraeli?", strict=True, fallback=fb)
        self.assertEqual(self.run_ops(ops), ["Drama"])
        ops = compile_decomposition("1. What are some words that describe movie The Vampire Bat?", strict=True, fallback=fb)
        self.assertEqual(self.run_ops(ops), ["vampires"])
        ops = compile_decomposition("1. What does Ingrid Bergman appear in?", strict=True, fallback=fb)
        self.assertEqual(self.run_ops(ops), ["Notorious", "Spellbound"])

    def test_template_order_most_literal_first(self) -> None:
        m = StepTemplates(TEMPLATES).match("What are some words that describe movie The Vampire Bat?")
        self.assertEqual(m["pattern"], "what are some words that describe movie [E]")
        self.assertEqual(m["entity"], "The Vampire Bat")

    def test_compiled_items_unchanged_with_fallback(self) -> None:
        fb = self.fallback(t=True, r=True)
        for dec in ("1. Who directed Disraeli?", "1. Who directed Disraeli?\n2. What movies did [#1] direct?",
                    "1. What movies did Ingrid Bergman star in?"):
            self.assertEqual(compile_decomposition(dec, strict=True, fallback=fb), compile_decomposition(dec, strict=True))

    def test_classifier_named_step_with_admissibility(self) -> None:
        fb = self.fallback(t=False, r=True)
        # "helmed" names no relation keyword the compiler knows; R picks directed_by for the movie
        ops = compile_decomposition("1. Which person helmed The Vampire Bat?", strict=True, fallback=fb)
        self.assertEqual(ops[0].op, "VALUES_OF_MOVIE")
        self.assertEqual(ops[0].movie, "The Vampire Bat")  # longest mention, not "Bat"
        self.assertEqual(self.run_ops(ops), ["Frank R. Strayer"])

    def test_placeholder_step_keeps_strict_type_check(self) -> None:
        fb = self.fallback(t=False, r=True)
        ops = compile_decomposition("1. Who directed Disraeli?\n2. Which films did [#1] helm?", strict=True, fallback=fb)
        self.assertEqual((ops[1].op, ops[1].relation), ("MOVIES_WITH_VALUE", "directed_by"))
        with self.assertRaises(TypeMismatchError):
            # step 1 yields movies; a movies-asking step on [#1] is a type mismatch, fallback or not
            compile_decomposition("1. What does Ingrid Bergman appear in?\n2. Which films did [#1] helm?",
                                  strict=True, fallback=self.fallback(t=True, r=True))

    def test_fallback_records_on_dump_rows(self) -> None:
        items = [{"question": "q", "hop_count": 1, "decomposition": "1. What film genre is Disraeli?"}]
        pred = self.tmp / "pred_on.json"
        pred.write_text(json.dumps(items), encoding="utf-8")
        m = evaluate_decomposition_rate(self.kg, pred, output_dir=self.tmp / "on", exclude_topic=True, strict=True,
                                        step_fallback=self.fallback(t=True, r=False))
        self.assertEqual(m.executed_ok, 1)
        self.assertEqual(m.as_dict()["step_fallback"]["steps_by_source"], {"template": 1})
        row = json.loads((self.tmp / "on" / "success.json").read_text(encoding="utf-8"))[0]
        self.assertEqual(row["step_fallback"][0]["pattern"], "what film genre is [E]")

    def test_mentions_are_word_bounded_longest_first(self) -> None:
        km = KBMentions(list(self.kg.entity_to_id), 2)
        self.assertEqual([m[2] for m in km.mentions("who helmed The Vampire Bat")], ["The Vampire Bat", "Bat"])
        self.assertEqual(km.mentions("Batman"), [])

    def test_head_sha_is_enforced(self) -> None:
        with self.assertRaises(SystemExit):
            RelationClassifier({**self.r_cfg, "head_sha256": "0" * 64}, encoder=StubEncoder())

    def test_norm_step_keeps_title_punctuation(self) -> None:
        self.assertEqual(norm_step("Who  directed Airplane! ?"), "Who directed Airplane!")


class TestLabels(_Case):
    def test_label_derivation(self) -> None:
        o = PathOracle(self.kg)
        self.assertEqual(derive_labels(self.kg, o, "Disraeli", ["Drama"]), ["has_genre:fwd"])
        # director == writer: ambiguous
        self.assertEqual(derive_labels(self.kg, o, "Disraeli", ["Alfred E. Green"]),
                         ["directed_by:fwd", "written_by:fwd"])
        self.assertEqual(derive_labels(self.kg, o, "Ingrid Bergman", ["Notorious", "Spellbound"]), ["starred_actors:rev"])
        self.assertEqual(derive_labels(self.kg, o, "Disraeli", ["Notorious"]), [])
        self.assertIsNone(derive_labels(self.kg, o, "Nope", ["Drama"]))

    def test_rows_exclude_eval_text_and_split_is_seeded(self) -> None:
        lines = ["what film genre is [Disraeli]\tDrama",
                 "what does [Ingrid Bergman] appear in\tNotorious|Spellbound",
                 "who directed [The Vampire Bat]\tFrank R. Strayer"]
        eval_qs = {"what does ingrid bergman appear in"}
        rows, stats = build_label_rows(self.kg, lines, eval_qs, seed=42, heldout_fraction=0.34)
        self.assertEqual(stats["excluded_equal_to_eval_question"], 1)
        self.assertNotIn("what does [Ingrid Bergman] appear in", [r["question"] for r in rows])
        rows2, _ = build_label_rows(self.kg, lines, eval_qs, seed=42, heldout_fraction=0.34)
        self.assertEqual(rows, rows2)
        self.assertEqual(pattern_of("What film genre is [Disraeli]"), "what film genre is [E]")
        t, info = build_templates([{**r, "split": "build"} for r in rows], min_support=1, min_purity=0.8)
        self.assertEqual({x["pattern"] for x in t}, {"what film genre is [E]", "who directed [E]"})


class TestFrozenArtifacts(unittest.TestCase):
    def test_templates_config_is_train_derived(self) -> None:
        t = json.loads((REPO_ROOT / "configs" / "metaqa_step_templates_exp046.json").read_text(encoding="utf-8"))
        self.assertTrue(t["source"]["train_file"].endswith("1-hop/vanilla/qa_train.txt"))
        self.assertGreater(len(t["templates"]), 0)
        for row in t["templates"]:
            self.assertEqual(row["pattern"].count("[E]"), 1)
            self.assertGreaterEqual(row["support"], t["source"]["min_support"])
        StepTemplates(t)

    def test_classifier_config_pins_head(self) -> None:
        p = REPO_ROOT / "configs" / "metaqa_relation_classifier_exp046.json"
        if not p.exists():
            self.skipTest("R not built yet")
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(sha256_file(REPO_ROOT / cfg["head_path"]), cfg["head_sha256"])
        head = json.loads((REPO_ROOT / cfg["head_path"]).read_text(encoding="utf-8"))
        t = json.loads((REPO_ROOT / "configs" / "metaqa_step_templates_exp046.json").read_text(encoding="utf-8"))
        self.assertEqual(head["train"]["labels_sha256"], t["source"]["labels_sha256"])  # same train-only build


if __name__ == "__main__":
    unittest.main()
