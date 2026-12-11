"""exp-050 (ADR 0056): R2 = exp-046's relation classifier recipe with its training lines doubled by their NTM versions.

No torch, no MetaQA data:
1. builder: the NTM file must be line-aligned with vanilla (refusals); the eval-text dedup checks both wordings;
   each kept vanilla row gets exactly one NTM row with the same labels, split and group key; an NTM line equal to
   its vanilla line counts twice in the training pairs; R's head reproduction compares within the tolerance;
2. configs: metaqa_kg_eval_r2.json differs from metaqa_kg_eval.json only in relation_classifier_config (and its
   note), like metaqa_kg_eval_r.json; the build config reuses exp-046's config and exp-049's NTM pin; the frozen R2
   config pins its head (when present) and copies R's matcher settings; run.sh pins the same sha;
3. report: the primary family is 3 Holm-corrected tests on NTM; verdicts; the non-inferiority-style reading; gains
   over the repaired input; the gap closed; strata; baseline pins and refusals.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from exp046_build_step_models import pattern_of, training_pairs  # noqa: E402
from exp050_build_r2 import check_alignment, extended_drop, head_equal, r2_rows  # noqa: E402
from exp050_report import (check_baseline, gains_over_input, gap_closed, noninferiority_reading,  # noqa: E402
                           primary_family, secondary_paired, strata_tables)
from metaqa_step_fallback import sha256_file  # noqa: E402

CONFIGS = REPO_ROOT / "configs"
EXP = REPO_ROOT / "experiments" / "exp-050"
PLACEHOLDERS = {"fwd": "[MOVIE]", "rev": "[PERSON]"}


def _cfg(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


VAN = ["what movies did [Ann Lee] direct\tFilm A|Film B",
       "what genre is [Film A]\tDrama",
       "who starred in [Film B]\tAnn Lee"]
NTM = ["what films did [Ann Lee] direct?\tFilm A|Film B",
       "What genre is [Film A]\tDrama",
       "who starred in [Film B]\tAnn Lee"]


def _rows():
    return [{"idx": 0, "question": "what movies did [Ann Lee] direct", "topic": "Ann Lee",
             "pattern": pattern_of("what movies did [Ann Lee] direct"), "labels": ["directed_by:rev"], "split": "build"},
            {"idx": 1, "question": "what genre is [Film A]", "topic": "Film A",
             "pattern": pattern_of("what genre is [Film A]"), "labels": ["has_genre:fwd"], "split": "heldout"},
            {"idx": 2, "question": "who starred in [Film B]", "topic": "Film B",
             "pattern": pattern_of("who starred in [Film B]"), "labels": ["starred_actors:fwd"], "split": "build"}]


class BuilderTest(unittest.TestCase):
    def test_alignment_ok_and_counts(self) -> None:
        self.assertEqual(check_alignment(VAN, NTM), {"lines": 3, "ntm_text_equal_vanilla_normalised": 2})

    def test_alignment_refusals(self) -> None:
        for bad in (NTM[:2],                                                   # count
                    [NTM[0], "What genre is [Film B]\tDrama", NTM[2]],         # topic
                    [NTM[0], "What genre is [Film A]\tComedy", NTM[2]],        # answer
                    [NTM[0], "What genre is Film A\tDrama", NTM[2]],           # no bracket
                    [NTM[0], "What [genre] is [Film A]\tDrama", NTM[2]]):      # two brackets
            with self.assertRaises(SystemExit):
                check_alignment(VAN, bad)

    def test_dedup_checks_both_wordings(self) -> None:
        self.assertEqual(extended_drop(VAN, NTM, {"what films did ann lee direct?"}), {0})
        self.assertEqual(extended_drop(VAN, NTM, {"what movies did ann lee direct"}), {0})
        self.assertEqual(extended_drop(VAN, NTM, {"who starred in film b"}), {2})
        self.assertEqual(extended_drop(VAN, NTM, {"nothing"}), set())

    def test_rows_doubled_same_labels_split_and_group(self) -> None:
        rows = r2_rows(_rows(), NTM, drop={2})
        self.assertEqual([(r["idx"], r["wording"]) for r in rows], [(0, "vanilla"), (0, "ntm"), (1, "vanilla"), (1, "ntm")])
        for v, n in zip(rows[::2], rows[1::2]):
            self.assertEqual({k: v[k] for k in ("labels", "split", "pattern", "topic")},
                             {k: n[k] for k in ("labels", "split", "pattern", "topic")})
        self.assertEqual(rows[1]["question"], "what films did [Ann Lee] direct?")
        self.assertEqual(rows[0]["question"], "what movies did [Ann Lee] direct")

    def test_training_pairs_weights(self) -> None:
        rows = r2_rows(_rows(), NTM, drop=set())
        tx, ty, tw = training_pairs(rows, PLACEHOLDERS)
        got = {(t, y): w for t, y, w in zip(tx, ty, tw)}
        # build split only (idx 1 is held out); the unchanged NTM line merges with its vanilla text (weight 2)
        self.assertEqual(got, {("what movies did [PERSON] direct", "directed_by:rev"): 1.0,
                               ("what films did [PERSON] direct", "directed_by:rev"): 1.0,
                               ("who starred in [MOVIE]", "starred_actors:fwd"): 2.0})
        # vanilla-only rows give exp-046's pairs
        tx0, _, tw0 = training_pairs(_rows(), PLACEHOLDERS)
        self.assertEqual(sorted(tx0), ["what movies did [PERSON] direct", "who starred in [MOVIE]"])
        self.assertEqual(list(tw0), [1.0, 1.0])

    def test_head_equal(self) -> None:
        a = {"classes": ["x", "y"], "coef": [[1.0, 2.0], [3.0, 4.0]], "intercept": [0.1, 0.2]}
        b = {"classes": ["x", "y"], "coef": [[1.0, 2.000001], [3.0, 4.0]], "intercept": [0.1, 0.2]}
        r = head_equal(a, b)
        self.assertFalse(r["exact"])
        self.assertAlmostEqual(r["max_abs_diff_coef"], 1e-6, places=9)
        self.assertTrue(head_equal(a, a)["exact"])
        self.assertFalse(head_equal(a, {**b, "classes": ["y", "x"]})["classes_equal"])


class ConfigTest(unittest.TestCase):
    def test_kg_eval_r2_differs_only_in_classifier_key(self) -> None:
        base, r, r2 = _cfg("metaqa_kg_eval.json"), _cfg("metaqa_kg_eval_r.json"), _cfg("metaqa_kg_eval_r2.json")
        strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}  # noqa: E731
        self.assertEqual(set(strip(r2)) - set(strip(base)), {"relation_classifier_config"})
        self.assertEqual({k: v for k, v in strip(r2).items() if k != "relation_classifier_config"}, strip(base))
        self.assertEqual(set(strip(r2)), set(strip(r)))
        self.assertEqual(r2["relation_classifier_config"], "metaqa_relation_classifier_exp050.json")
        self.assertNotIn("step_templates_config", r2)

    def test_build_config_reuses_exp046_and_exp049_pins(self) -> None:
        c, base = _cfg("exp050_r2_build.json"), _cfg("exp046_step_models.json")
        pool = _cfg("metaqa_pool_ntm_train.json")
        self.assertEqual(c["seed"], base["seed"])
        self.assertEqual(c["base_config"], "exp046_step_models.json")
        self.assertEqual(c["ntm_train"]["sha256"], pool["ntm_train"]["1"]["sha256"])
        self.assertEqual(c["ntm_train"]["lines"], pool["ntm_train"]["1"]["lines"])
        self.assertEqual(c["vanilla_train_sha256"], pool["vanilla_train"]["1"]["sha256"])
        self.assertTrue(set(base["exclude_eval_question_keys"]) <= set(c["exclude_eval_question_keys"]))
        self.assertIn("metaqa_ntm250_questions_template", c["exclude_eval_question_keys"])
        self.assertNotEqual(c["head_out"], base["classifier"]["head_out"])
        self.assertLess(c["recipe_reproduction_tolerance"], 1e-3)

    def test_frozen_r2_config_and_run_sh_pin(self) -> None:
        p = CONFIGS / "metaqa_relation_classifier_exp050.json"
        if not p.exists():
            self.skipTest("R2 not built yet")
        r2, r = json.loads(p.read_text(encoding="utf-8")), _cfg("metaqa_relation_classifier_exp046.json")
        for k in ("min_entity_len", "max_candidates", "entity_choice"):
            self.assertEqual(r2[k], r[k])
        self.assertNotEqual(r2["head_sha256"], r["head_sha256"])
        head = REPO_ROOT / r2["head_path"]
        self.assertEqual(sha256_file(head), r2["head_sha256"])
        self.assertFalse(head.read_bytes().endswith(b"\n"))
        run_sh = (EXP / "run.sh").read_text(encoding="utf-8")
        self.assertIn(f"R2_HEAD_SHA={r2['head_sha256']}", run_sh)

    def test_report_baseline_pins(self) -> None:
        c, e49 = _cfg("exp050_report.json"), _cfg("exp049_report.json")
        b = c["baselines"]
        for mine, theirs in (("ntm_repaired", "ntm_repaired"), ("ntm_r", "ntm_exp046_r"),
                             ("van_repaired", "van_repaired"), ("van_r", "van_exp046_r")):
            self.assertEqual(b[mine]["analysis_sha256_lf"], e49["baselines"][theirs]["analysis_sha256_lf"])
            self.assertEqual(b[mine]["path"], e49["baselines"][theirs]["path"])
        self.assertEqual(b["fresh_r"]["path"], ["per_arm", "exp046_r"])
        self.assertEqual(c["noninferiority_margin"], 0.02)


def _rows_em(qs, correct):
    return {q: {"em": float(correct(i))} for i, q in enumerate(qs)}


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.q = {s: {h: [f"{s} q{h}-{i}" for i in range(250)] for h in (1, 2, 3)} for s in ("ntm", "van", "fresh")}

    def qset(self, s, h):
        return [q for hh in (1, 2, 3) for q in self.q[s][hh]] if h == "all" else self.q[s][h]

    def _arm(self, s, n):  # first n items of every hop correct
        return {q: {"em": float(i < n)} for h in (1, 2, 3) for i, q in enumerate(self.q[s][h])}

    def test_primary_family(self) -> None:
        fam = primary_family({"ntm_r2": self._arm("ntm", 180)}, {"ntm_r": self._arm("ntm", 170)}, self.qset, 42, 200, 0.05)
        self.assertTrue(fam["complete"])
        self.assertEqual(fam["family_size"], 3)
        t = fam["tests"][0]
        self.assertEqual((t["only_a"], t["only_b"], t["gain_count"]), (10, 0, 10))
        self.assertEqual(t["verdict"], "R2 higher")
        self.assertLessEqual(t["mcnemar_exact_p"], t["holm_p"])
        fam = primary_family({"ntm_r2": self._arm("ntm", 168)}, {"ntm_r": self._arm("ntm", 170)}, self.qset, 42, 200, 0.05)
        self.assertEqual(fam["tests"][1]["verdict"], "no significant difference")
        fam = primary_family({"ntm_r2": self._arm("ntm", 150)}, {"ntm_r": self._arm("ntm", 170)}, self.qset, 42, 200, 0.05)
        self.assertEqual(fam["tests"][2]["verdict"], "R2 lower")
        fam = primary_family({}, {"ntm_r": self._arm("ntm", 170)}, self.qset, 42, 200, 0.05)
        self.assertFalse(fam["complete"])
        self.assertIsNone(fam["tests"][0]["holm_p"])

    def test_noninferiority_reading(self) -> None:
        self.assertEqual(noninferiority_reading({"gain_ci95_paired_bootstrap": [-0.019, 0.01]}, 0.02),
                         "not worse than R beyond the margin")
        self.assertEqual(noninferiority_reading({"gain_ci95_paired_bootstrap": [-0.03, 0.01]}, 0.02),
                         "cannot exclude a loss of more than the margin")
        sec = secondary_paired("van", {"van_r2": self._arm("van", 200)}, {"van_r": self._arm("van", 200)},
                               self.qset, 42, 200, 0.05, 0.02)
        self.assertEqual(set(sec), {"1", "2", "3", "all"})
        self.assertEqual(sec["1"]["noninferiority_reading"], "not worse than R beyond the margin")
        self.assertEqual(secondary_paired("fresh", {}, {}, self.qset, 42, 200, 0.05, 0.02), {})

    def test_gains_gap_and_strata(self) -> None:
        scored = {"ntm_r2": self._arm("ntm", 180), "van_r2": self._arm("van", 210)}
        base = {"ntm_repaired": self._arm("ntm", 140), "ntm_r": self._arm("ntm", 170), "van_r": self._arm("van", 210)}
        g = gains_over_input("ntm", scored, base, self.qset)
        self.assertEqual((g["1"]["em_count_repaired"], g["1"]["em_count_r"], g["1"]["em_count_r2"]), (140, 170, 180))
        self.assertEqual((g["1"]["gained_vs_input_r2"], g["1"]["em_lost_vs_input_r2"]), (40, 0))
        gap = gap_closed(scored, base, self.qset)
        self.assertEqual((gap["1"]["gap_count"], gap["1"]["closed_count"]), (40, 10))
        self.assertAlmostEqual(gap["1"]["closed_share"], 0.25)
        self.assertEqual(gap["all"]["gap_count_r2"], 3 * 30)
        strata = {str(h): ["unchanged"] * 50 + ["changed_new_wording"] * 200 for h in (1, 2, 3)}
        st = strata_tables(strata, scored, base, self.qset)
        self.assertEqual(st["changed_new_wording"]["1"], {"n": 200, "em_count_r2": 130, "em_count_r": 120,
                                                           "gain_count": 10, "r2_only": 10, "r_only": 0})
        with self.assertRaises(SystemExit):
            strata_tables({"1": ["unchanged"], "2": [], "3": []}, scored, base, self.qset)

    def test_baseline_check_refuses_wrong_hash_or_count(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for f in ("success.json", "compile_fail.json", "exec_fail.json"):
                (d / f).write_bytes(b"[]\r\n")
            lf = hashlib.sha256(b"[]\n").hexdigest()
            metrics = d / "m.json"
            metrics.write_text(json.dumps({"per_arm": {"x": {str(h): {"em": {"count": 170}} for h in (1, 2, 3)}}}))
            pin = {"analysis_sha256_lf": {f: lf for f in ("success.json", "compile_fail.json", "exec_fail.json")},
                   "metrics": str(metrics), "path": ["per_arm", "x"]}
            rows = self._arm("ntm", 170)
            check_baseline("ntm_r", d, pin, rows, lambda h: self.qset("ntm", h))  # passes
            with self.assertRaises(SystemExit):
                check_baseline("ntm_r", d, pin, self._arm("ntm", 169), lambda h: self.qset("ntm", h))
            bad = {**pin, "analysis_sha256_lf": {**pin["analysis_sha256_lf"], "success.json": "0" * 64}}
            with self.assertRaises(SystemExit):
                check_baseline("ntm_r", d, bad, rows, lambda h: self.qset("ntm", h))


class RunShTest(unittest.TestCase):
    def test_steps_and_gates(self) -> None:
        s = (EXP / "run.sh").read_text(encoding="utf-8")
        for step in ("build)", "inputs)", "identity)", "arms)", "report)", "all)"):
            self.assertIn(step, s)
        self.assertIn("EXP046_FROZEN=7f9841a817a8657caed019d2f975f74bc2de4c3e", s)
        self.assertIn("metaqa_kg_eval_r2.json", s)
        # every eval-set step goes through the freeze gate
        for step in ("identity)", "arms)", "report)"):
            body = s.split(f"  {step}", 1)[1].split(";;", 1)[0]
            self.assertIn("frozen", body)


if __name__ == "__main__":
    unittest.main()
