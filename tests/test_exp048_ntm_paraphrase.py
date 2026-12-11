"""exp-048 (ADR 0054): MetaQA's NTM paraphrases of eval250, their configs and their report.

1. The builder's aligned mode: items = a manifest's lines, question text from the same line of a
   paraphrase file; refuses on a changed answer, a changed topic entity, a line-count mismatch, a
   manifest that does not hash, or repeated paraphrased texts. Without the keys nothing changes.
2. The committed manifest: exp-039's items in exp-039's order; the pinned NTM sha256s; the committed
   checks (pool overlap 0) and the wording strata.
3. On the real data, when present: the NTM manifest reproduces.
4. Config identity: every NTM config equals its eval250 counterpart except the eval-set keys.
5. The report: exp-047's fixes and family unchanged; pairing, vanilla-arm checks, NTM-vs-vanilla,
   T-vs-R and strata on synthetic arms.
6. run.sh (bash syntax, steps, decode gate on a synthetic decode, vanilla_inputs) and the notebook
   (no runtime.unassign() call; Drive mount skipped when mounted).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_metaqa_eval_set import align_items, build_aligned, parse_line, whole_file_alignment  # noqa: E402
from exp047_report import ARMS, build_family  # noqa: E402
from exp048_report import (check_vanilla_arm, pair_items, paired_ntm_vs_vanilla, strata_tables,  # noqa: E402
                           t_vs_r)
from exp048_wording_strata import stratum, wording  # noqa: E402
from run_config import load_paths, resolve_path  # noqa: E402

CONFIGS = REPO_ROOT / "configs"
EXP = REPO_ROOT / "experiments" / "exp-048"
NTM_MANIFEST = EXP / "eval_set_manifest.json"
EVAL250_MANIFEST = REPO_ROOT / "experiments" / "exp-039" / "eval_set_manifest.json"
RUN_SH = (EXP / "run.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
NOTEBOOK = REPO_ROOT / "notebooks" / "exp-048_metaqa_ntm_colab.ipynb"


def _working_bash() -> str | None:
    for cand in (shutil.which("bash"), "C:/Program Files/Git/bin/bash.exe"):
        if cand and Path(cand).exists():
            try:
                r = subprocess.run([cand, "-c", "echo ok"], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if r.returncode == 0 and r.stdout.strip() == "ok":
                return cand
    return None


BASH = _working_bash()


def _bash_fn(name: str) -> str:
    start = RUN_SH.index(f"{name}() {{")
    return RUN_SH[start: RUN_SH.index("\nPYEOF\n}\n", start) + 8]


def _cfg(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def _differing_keys(a: dict, b: dict) -> set:
    keys = {k for k in set(a) | set(b) if not k.startswith("_")}
    return {k for k in keys if a.get(k) != b.get(k)}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _van(n: int, h: int) -> list[str]:
    return [f"what films did [h{h} person {i}] act in\tfilm {i}|film {i}b" for i in range(n)]


def _ntm(n: int, h: int) -> list[str]:
    return [f"Which movies did [h{h} person {i}] play in\tfilm {i}|film {i}b" for i in range(n)]


class AlignItemsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.van, self.ntm = _van(20, 1), _ntm(20, 1)
        self.idx = [2, 5, 11]
        self.hashes = [_sha(parse_line(self.van[i])[0]) for i in self.idx]

    def test_aligned_items_take_the_paraphrase_text_and_vanilla_gold(self) -> None:
        rows, same = align_items(self.van, self.ntm, self.idx, self.hashes)
        self.assertEqual([r[0] for r in rows], [f"Which movies did h1 person {i} play in" for i in self.idx])
        self.assertEqual([r[1] for r in rows], [f"h1 person {i}" for i in self.idx])
        self.assertEqual([r[2] for r in rows], [f"film {i}|film {i}b" for i in self.idx])
        self.assertEqual(same, [False, False, False])
        ntm = list(self.ntm)
        ntm[5] = self.van[5].replace("what", "WHAT")   # an unchanged round trip (case only)
        self.assertEqual(align_items(self.van, ntm, self.idx, self.hashes)[1], [False, True, False])

    def test_refusals(self) -> None:
        bad_ans = list(self.ntm)
        bad_ans[5] = bad_ans[5].replace("film 5b", "film X")
        bad_topic = list(self.ntm)
        bad_topic[11] = bad_topic[11].replace("[h1 person 11]", "[h1 person 12]")
        for ntm in (bad_ans, bad_topic, self.ntm[:-1]):
            with self.assertRaises(SystemExit):
                align_items(self.van, ntm, self.idx, self.hashes)
        with self.assertRaises(SystemExit):
            align_items(self.van, self.ntm, self.idx, ["0" * 64] * 3)

    def test_whole_file_alignment_counts(self) -> None:
        ntm = list(self.ntm)
        ntm[0] = self.van[0]
        self.assertEqual(whole_file_alignment(self.van, ntm),
                         {"lines": 20, "answers_equal": 20, "topic_entity_equal": 20, "text_equal_normalised": 1})
        with self.assertRaises(SystemExit):
            whole_file_alignment(self.van, ntm[:-1])


class BuildAlignedTest(unittest.TestCase):
    """build_aligned end to end on a synthetic data root and manifest."""

    def _setup(self, d: Path, ntm_mut=None, van_mut=None) -> tuple[dict, dict, Path, Path]:
        cfg = {"hops": [1, 2], "n_per_hop": 3, "source": {"url": "x"}, "source_files": {},
               "align_manifest": str(d / "m.json"),
               "paraphrase": {"source_dir_key": "ntm_dir", "subdir": "ntm", "source": {"url": "y"}, "files": {}}}
        man = {"hops": {}}
        for h in (1, 2):
            van, ntm = _van(30, h), _ntm(30, h)
            if ntm_mut:
                ntm = ntm_mut(h, ntm)
            if van_mut:
                van = van_mut(h, van)
            for sub, lines, key in (("vanilla", van, "source_files"), ("ntm", ntm, None)):
                raw = "".join(x + "\n" for x in lines).encode("utf-8")
                base = d / ("van" if sub == "vanilla" else "ntmroot") / f"{h}-hop" / sub
                base.mkdir(parents=True)
                (base / "qa_test.txt").write_bytes(raw)
                pin = {"sha256": hashlib.sha256(raw).hexdigest(), "lines": len(lines)}
                (cfg["source_files"] if key else cfg["paraphrase"]["files"])[str(h)] = pin
            idx = [1, 4, 9]
            man["hops"][str(h)] = {"source_sha256": cfg["source_files"][str(h)]["sha256"], "line_indices_0based": idx,
                                   "question_sha256": [_sha(parse_line(van[i])[0]) for i in idx]}
        (d / "m.json").write_text(json.dumps(man), encoding="utf-8")
        paths = {"datasets": {"ntm_dir": str(d / "ntmroot")}}
        out = d / "out"
        out.mkdir()
        return cfg, paths, d / "van", out

    def test_builds_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            cfg, paths, src, out = self._setup(Path(t))
            m = build_aligned(cfg, paths, Path(t), src, out)
            self.assertEqual(m["mode"], "aligned")
            for h in ("1", "2"):
                self.assertEqual(m["hops"][h]["line_indices_0based"], [1, 4, 9])
                self.assertEqual(m["hops"][h]["text_equal_vanilla_normalised_count"], 0)
                self.assertEqual(m["hops"][h]["whole_file_alignment"]["answers_equal"], 30)
            qs = (out / "refined_1hop.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(qs, [f"Which movies did h1 person {i} play in" for i in (1, 4, 9)])
            self.assertEqual(m["hops"]["1"]["question_sha256"], [_sha(q) for q in qs])
            self.assertEqual((out / "answers_2hop.txt").read_text(encoding="utf-8").splitlines(),
                             [f"film {i}|film {i}b" for i in (1, 4, 9)])

    def test_repeated_paraphrase_text_is_refused(self) -> None:
        """Two items with the same topic entity whose paraphrases collapse to one text cannot be scored
        (gold is keyed by question text): refused."""
        def van(h, lines):
            if h == 1:
                lines[9] = "who directed [h1 person 4]\tfilm 9|film 9b"
            return lines

        def ntm(h, lines):
            if h == 1:
                lines[9] = "Which movies did [h1 person 4] play in\tfilm 9|film 9b"   # = line 4's paraphrase
            return lines
        def ntm_distinct(h, lines):
            if h == 1:
                lines[9] = "Who was the director of [h1 person 4]\tfilm 9|film 9b"
            return lines
        with tempfile.TemporaryDirectory() as t:
            cfg, paths, src, out = self._setup(Path(t), ntm_mut=ntm_distinct, van_mut=van)
            build_aligned(cfg, paths, Path(t), src, out)   # distinct paraphrases: passes
        with tempfile.TemporaryDirectory() as t:
            cfg, paths, src, out = self._setup(Path(t), ntm_mut=ntm, van_mut=van)
            with self.assertRaises(SystemExit) as cm:
                build_aligned(cfg, paths, Path(t), src, out)
            self.assertIn("repeated", str(cm.exception))

    def test_pinned_sha_mismatch_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            cfg, paths, src, out = self._setup(Path(t))
            cfg["paraphrase"]["files"]["2"]["sha256"] = "0" * 64
            with self.assertRaises(SystemExit):
                build_aligned(cfg, paths, Path(t), src, out)


class CommittedArtifactsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = json.loads(NTM_MANIFEST.read_text(encoding="utf-8"))
        self.ev = json.loads(EVAL250_MANIFEST.read_text(encoding="utf-8"))

    def test_items_are_eval250_in_order(self) -> None:
        self.assertEqual(self.m["mode"], "aligned")
        cfg = _cfg("metaqa_eval_set_ntm250.json")
        for h in ("1", "2", "3"):
            a, b = self.m["hops"][h], self.ev["hops"][h]
            self.assertEqual(a["line_indices_0based"], b["line_indices_0based"])
            self.assertEqual(a["vanilla_question_sha256"], b["question_sha256"])
            self.assertEqual(a["source_sha256"], b["source_sha256"])
            self.assertEqual(a["paraphrase_sha256"], cfg["paraphrase"]["files"][h]["sha256"])
            w = a["whole_file_alignment"]
            self.assertEqual(w["answers_equal"], w["lines"])
            self.assertEqual(w["topic_entity_equal"], w["lines"])
            self.assertEqual(len(set(a["question_sha256"])), 250)
        self.assertEqual([self.m["hops"][h]["text_equal_vanilla_normalised_count"] for h in "123"], [41, 59, 42])

    def test_committed_checks(self) -> None:
        o = json.loads((EXP / "overlap_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(o["few_shot_pool"]["overlap_with_ntm"], 0)
        self.assertEqual(o["few_shot_pool"]["pool_questions"], 89)
        self.assertEqual(o["distinct_normalised_questions"], 750)
        self.assertTrue(all(v["same_line_indices_in_order"] and v["same_vanilla_question_sha256"]
                            for v in o["pairing_with_eval250"].values()))

    def test_committed_strata(self) -> None:
        s = json.loads((EXP / "wording_strata.json").read_text(encoding="utf-8"))
        for h in ("1", "2", "3"):
            labels = s["hops"][h]["strata"]
            self.assertEqual(len(labels), 250)
            self.assertEqual([x == "unchanged" for x in labels], self.m["hops"][h]["text_equal_vanilla_normalised"])
            self.assertEqual(sum(s["hops"][h]["counts"].values()), 250)
        self.assertEqual(s["hops"]["1"]["t_templates_match_whole_question"]["vanilla"], 250)

    def test_stratum_rule(self) -> None:
        train = {wording("what films did [X] star in")}
        self.assertEqual(stratum("what films did [A] star in", "What films did [A]  star in", train), "unchanged")
        self.assertEqual(stratum("which films did [A] act in", "what films did [A] star in", train), "changed_train_wording")
        self.assertEqual(stratum("what films did [A] star in", "which movies have [A] played", train), "changed_new_wording")


class RealDataReproductionTest(unittest.TestCase):
    """Skipped without the pinned vanilla and NTM qa_test.txt files."""

    def test_ntm_manifest_reproduces(self) -> None:
        paths = load_paths("paths.json")
        root = Path(paths["data_root_resolved"])
        src = resolve_path(paths["datasets"]["metaqa_vanilla_dir"], root)
        ntm = resolve_path(paths["datasets"]["metaqa_ntm_dir"], root)
        if not all((src / f"{h}-hop" / "vanilla" / "qa_test.txt").exists() and
                   (ntm / f"{h}-hop" / "ntm" / "qa_test.txt").exists() for h in (1, 2, 3)):
            self.skipTest("vanilla / NTM MetaQA test files not present")
        cfg = _cfg("metaqa_eval_set_ntm250.json")
        with tempfile.TemporaryDirectory() as t:
            m = build_aligned(cfg, paths, root, src, Path(t))
        want = json.loads(NTM_MANIFEST.read_text(encoding="utf-8"))
        for d in (m, want):
            d.pop("created_utc", None)
        self.assertEqual(json.loads(json.dumps(m)), want)


class ConfigIdentityTest(unittest.TestCase):
    def test_decoder_config_is_exp039s_except_the_question_file(self) -> None:
        a, b = _cfg("decomposer_metaqa_ntm250.json"), _cfg("decomposer_metaqa_eval250.json")
        self.assertEqual(_differing_keys(a, b), {"questions_template_key"})
        self.assertEqual(a["questions_template_key"], "metaqa_ntm250_questions_template")
        self.assertNotIn("prompt_variant", a)

    def test_scoring_configs_differ_only_in_the_eval_set(self) -> None:
        pairs = {
            ("answer_accuracy_metaqa_ntm250.json", "answer_accuracy_metaqa_eval250.json"):
                {"questions_template_key", "answers_template_key"},
            ("metaqa_compile_execute_ntm250.json", "metaqa_compile_execute_eval250.json"):
                {"answer_accuracy_config", "run_subdir"},
            ("metaqa_compile_execute_ntm250_entnorm.json", "metaqa_compile_execute_eval250_entnorm.json"):
                {"answer_accuracy_config", "run_subdir"},
            ("metaqa_gold_path_check_ntm250.json", "metaqa_gold_path_check_eval250.json"):
                {"questions_template_key", "answers_template_key", "topics_template_key", "run_subdir"},
            ("metaqa_eval_set_ntm250.json", "metaqa_eval_set.json"):
                {"output_dir_key", "align_manifest", "paraphrase"},
        }
        for (ntm, orig), want in pairs.items():
            self.assertEqual(_differing_keys(_cfg(ntm), _cfg(orig)), want, ntm)

    def test_ntm_path_keys(self) -> None:
        ds = _cfg("paths.json")["datasets"]
        for k in ("questions", "answers", "topics"):
            self.assertEqual(ds[f"metaqa_ntm250_{k}_template"], ds[f"metaqa_eval250_{k}_template"].replace("eval250", "ntm250"))
        self.assertEqual(ds["metaqa_ntm250_dir"], "metaqa/ntm250")
        self.assertEqual(ds["metaqa_ntm_dir"], "metaqa/ntm_mirror")


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _cfg("exp048_report.json")
        self.qs = {h: [f"n{h}_{i}" for i in range(250)] for h in (1, 2, 3)}
        raw = {q: {"em": 0.0} for h in self.qs for q in self.qs[h]}
        self.scored = {"raw": raw}
        for arm, k in (("repaired", 40), ("repaired_norm", 40), ("exp046_t", 45), ("exp046_r", 60), ("exp046_tr", 60)):
            self.scored[arm] = {q: {"em": 1.0 if int(q.split("_")[1]) < k else 0.0} for q in raw}

    def qset(self, hop):
        return [q for h in (1, 2, 3) if hop in ("all", h) for q in self.qs[h]]

    def test_fixes_are_exp047s(self) -> None:
        self.assertEqual(self.cfg["fixes"], _cfg("exp047_report.json")["fixes"])
        self.assertEqual(self.cfg["descriptive_arms"]["raw"], _cfg("exp047_report.json")["descriptive_arms"]["raw"])
        self.assertEqual(set(k for k in self.cfg["vanilla_arms"] if not k.startswith("_")), set(ARMS))
        self.assertEqual(self.cfg["questions_template_key"], "metaqa_ntm250_questions_template")

    def test_family_is_the_12_test_family(self) -> None:
        fam = build_family(self.cfg["fixes"], self.scored, self.qset, 42, 200, 0.05)
        self.assertTrue(fam["complete"])
        self.assertEqual(fam["family_size"], 12)
        tr = t_vs_r(self.cfg["t_vs_r"], fam, self.scored, self.qset)
        self.assertEqual(tr["per_hop"]["1"]["T"]["ntm_gain_count"], 5)
        self.assertEqual(tr["per_hop"]["1"]["R"]["ntm_gain_count"], 20)
        self.assertEqual(tr["per_hop"]["1"]["r_vs_t_on_ntm"], {"r_only": 15, "t_only": 0,
                                                                "mcnemar_exact_p": tr["per_hop"]["1"]["r_vs_t_on_ntm"]["mcnemar_exact_p"]})
        self.assertIsNone(tr["per_hop"]["2"]["T"]["ntm_over_eval250"])   # eval250 T gain at hop 2 is 0

    def test_pairing_and_ntm_vs_vanilla(self) -> None:
        ntm_gold = {q: (h, {f"a{i}"}) for h in (1, 2, 3) for i, q in enumerate(self.qs[h])}
        van_gold = {f"v{h}_{i}": (h, {f"a{i}"}) for h in (1, 2, 3) for i in range(250)}
        pairs = pair_items(ntm_gold, van_gold)
        self.assertEqual(pairs["n2_7"], "v2_7")
        van_raw = {q: {"em": 1.0 if int(q.split("_")[1]) < 30 else 0.0} for q in van_gold}
        r = paired_ntm_vs_vanilla(self.scored["repaired"], van_raw, pairs, self.qset(1), 42, 200, 0.05)
        self.assertEqual((r["ntm_only"], r["vanilla_only"], r["diff_count"]), (10, 0, 10))
        bad = dict(van_gold)
        bad["v3_5"] = (3, {"other"})
        with self.assertRaises(SystemExit):
            pair_items(ntm_gold, bad)
        st = {str(h): ["unchanged"] * 50 + ["changed_new_wording"] * 200 for h in (1, 2, 3)}
        tab = strata_tables(st, self.cfg["fixes"], self.scored, {"raw": van_raw}, pairs, self.qset)
        self.assertEqual(tab["unchanged"]["1"]["n"], 50)
        self.assertEqual(tab["unchanged"]["1"]["em_count_ntm"]["repaired"], 40)
        self.assertEqual(tab["unchanged"]["1"]["em_count_vanilla"]["raw"], 30)
        self.assertEqual(tab["changed_new_wording"]["all"]["fix_gain_ntm"]["exp046_R"]["gain_count"], 30)
        self.assertEqual(tab["changed_train_wording"]["all"]["n"], 0)

    def test_vanilla_arm_check(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            gold = {f"v{h}_{i}": (h, {"a"}) for h in (1, 2, 3) for i in range(250)}
            succ = [{"question": q, "kg_results": ["a"]} for q in gold if int(q.split("_")[1]) < 196]
            fail = [{"question": q} for q in gold if int(q.split("_")[1]) >= 196]
            (d / "success.json").write_text(json.dumps(succ), encoding="utf-8")
            (d / "compile_fail.json").write_text(json.dumps(fail), encoding="utf-8")
            (d / "exec_fail.json").write_text("[]", encoding="utf-8")
            from metaqa_arm_report import score_arm
            scored = score_arm(d, gold)
            pin = {"analysis_sha256_lf": {f: hashlib.sha256((d / f).read_bytes()).hexdigest()
                                          for f in ("success.json", "compile_fail.json", "exec_fail.json")}}
            ref = {"metrics": "experiments/exp-043/metrics.json", "path": ["per_arm", "qwen_prompted", "after", "all"]}

            def q(h):
                return [x for x in gold if gold[x][0] == h]
            with self.assertRaises(SystemExit):   # counts 196/196/196 != committed 196/214/231
                check_vanilla_arm("repaired", d, pin, ref, scored, q)
            pin["analysis_sha256_lf"]["exec_fail.json"] = "0" * 64
            with self.assertRaises(SystemExit) as cm:
                check_vanilla_arm("repaired", d, pin, ref, scored, q)
            self.assertIn("sha256", str(cm.exception))


class RunShAndNotebookTest(unittest.TestCase):
    def test_steps(self) -> None:
        for step in ("eval_set", "smoke", "decode", "oracle", "ce_raw", "repair", "ce_repaired", "ce_repaired_norm",
                     "ce_exp046", "vanilla_inputs", "report", "cpu_after_gpu"):
            self.assertIn(f"\n  {step})", RUN_SH, step)
        self.assertIn("--config metaqa_eval_set_ntm250.json", RUN_SH)
        self.assertIn("DECODE_CFG=decomposer_metaqa_ntm250.json", RUN_SH)
        self.assertIn('--model qwen3_5_9b --config "$DECODE_CFG" \\\n        --seed 42 --quantization 4bit --output-root', RUN_SH)
        self.assertNotIn("single_lookup", RUN_SH)
        self.assertNotIn("fresh", RUN_SH.replace("refresh", ""))
        self.assertIn("cpu_after_gpu) for s in ce_raw repair ce_repaired ce_repaired_norm ce_exp046 oracle vanilla_inputs report;", RUN_SH)
        self.assertIn('ce "$CE_CFG" "$R/repaired/predictions/results.json" "$R/exp046_$f/ce" "metaqa_kg_eval_$f.json"', RUN_SH)
        self.assertEqual(RUN_SH.split("EXP046_FROZEN=")[1].split("\n")[0].strip(), "7f9841a817a8657caed019d2f975f74bc2de4c3e")
        self.assertIn("NTM_RAW=https://raw.githubusercontent.com/000Justin000/agnav/"
                      + _cfg("metaqa_eval_set_ntm250.json")["paraphrase"]["source"]["revision"], RUN_SH)

    @unittest.skipUnless(BASH, "no working bash")
    def test_bash_syntax(self) -> None:
        r = subprocess.run([BASH, "-n"], input=RUN_SH, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipUnless(BASH, "no working bash")
    def test_vanilla_inputs_copies_and_skips(self) -> None:
        step = RUN_SH[RUN_SH.index("\n  vanilla_inputs)") + 1: RUN_SH.index("\n  report)")]
        body = step.split(")\n", 1)[1].rsplit(";;", 1)[0]
        with tempfile.TemporaryDirectory() as t:
            v46 = Path(t) / "e46"
            for rel in ("inputs/stored/exp039_qwen_prompted_ce", "inputs/stored/A_ce", "arms/A+T", "arms/A+R",
                        "arms/A+TR", "inputs/stored/oracle_ce"):
                a = v46 / rel / "analysis"
                a.mkdir(parents=True)
                for f in ("success.json", "compile_fail.json", "exec_fail.json"):
                    (a / f).write_text(rel, encoding="utf-8")
            script = (f'set -euo pipefail\nR="{Path(t).as_posix()}/R"\nlog() {{ echo "$*"; }}\n'
                      f'VANILLA_EXP046="{v46.as_posix()}"\n' + body)
            r = subprocess.run([BASH, "-c", script], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("NOT available: vanilla repaired_norm", r.stdout)
            got = (Path(t) / "R" / "vanilla" / "exp046_r" / "analysis" / "success.json").read_text(encoding="utf-8")
            self.assertEqual(got, "arms/A+R")
            self.assertFalse((Path(t) / "R" / "vanilla" / "repaired_norm").exists())
            r = subprocess.run([BASH, "-c", script], capture_output=True, text=True)
            self.assertIn("already present", r.stdout)

    def test_notebook(self) -> None:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        src = "\n".join("".join(c["source"]) for c in code)
        for step in ("eval_set", "smoke", "decode"):
            self.assertIn(f'run_step("{step}")', src)
        for needle in ("launch_sha.txt", "colab_setup_data.py", "EXP048_COMMIT", "/content/drive/MyDrive/thesis-exp-048",
                       'os.environ["MPLBACKEND"] = "Agg"', "finally:", "finalize(RUN_ERROR)", "--parts metaqa",
                       "decode_gate.json", "results.sha256", "fetch -q origin {SHA}", "experiments/exp-048/run.sh",
                       'if not os.path.isdir("/content/drive/MyDrive"):\n        from google.colab import drive'):
            self.assertIn(needle, src)
        # the runtime is never released by the notebook (the owner decides): no unassign() call in any code line
        code_lines = [ln.split("#", 1)[0] for ln in src.splitlines()]
        self.assertFalse([ln for ln in code_lines if "unassign" in ln])
        self.assertNotIn("from google.colab import runtime", src)
        self.assertNotIn("userdata", src)
        self.assertNotIn("exp-047", src)
        self.assertNotIn("fresh", src.lower().replace("a fresh drive_out", ""))
        for c in code:
            compile("".join(c["source"]), "<cell>", "exec")
        pin = "".join(code[0]["source"]).split('os.environ.get("EXP048_COMMIT", "')[1].split('"')[0]
        self.assertTrue(pin == "__PIN__" or (len(pin) == 40 and all(ch in "0123456789abcdef" for ch in pin)), pin)


@unittest.skipUnless(BASH, "no working bash")
class DecodeGateTest(unittest.TestCase):
    """decode_gate on a synthetic decode built from exp-039 qwen_prompted's recorded snapshot."""

    def _run(self, mutate=None) -> tuple[int, dict]:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        cfg = json.loads((REPO_ROOT / "experiments/exp-039/run_configs/qwen_prompted.json").read_text(encoding="utf-8"))
        cfg["questions_template_key"] = "metaqa_ntm250_questions_template"
        cfg["git"] = {"commit": head, "dirty": False}
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            rows = []
            for h in (1, 2, 3):
                qs = [f"paraphrase {h} {i}" for i in range(250)]
                f = data / "metaqa" / "ntm250" / f"refined_{h}hop.txt"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("".join(q + "\n" for q in qs), encoding="utf-8")
                rows += [{"question": q, "hop_count": h, "prompt_hop_count": None, "few_shot_source": "similarity",
                          "decomposition": "1. x", "step_lines": h} for q in qs]
            if mutate:
                mutate(cfg, rows)
            d = t / "runs" / "decode" / "decomposer" / "r1"
            d.mkdir(parents=True)
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (d / "results.json").write_text(json.dumps(rows), encoding="utf-8")
            (d / "metrics.json").write_text(json.dumps({"model_size": {"ceiling_asserted": True}, "dry_run": False}),
                                            encoding="utf-8")
            script = f'PY="{Path(sys.executable).as_posix()}"\n' + _bash_fn("decode_gate") + \
                f'\ndecode_gate "{d.as_posix()}" "{data.as_posix()}"\n'
            r = subprocess.run([BASH, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True)
            gate = json.loads((t / "runs" / "decode" / "decode_gate.json").read_text(encoding="utf-8"))
        return r.returncode, gate

    def test_exp039_settings_on_the_ntm_set_pass(self) -> None:
        rc, gate = self._run()
        self.assertEqual(rc, 0, gate)
        self.assertTrue(gate["ok"])

    def test_a_changed_prompt_variant_or_set_fails(self) -> None:
        def prompt(cfg, rows):
            cfg["prompt_sha256"] = "0" * 64
        def variant(cfg, rows):
            cfg["prompt_variant"] = {"name": "single_lookup_v1"}
        def wrong_set(cfg, rows):
            rows[0]["question"] = "a vanilla eval250 question"
        def wrong_key(cfg, rows):
            cfg["questions_template_key"] = "metaqa_eval250_questions_template"
        for m, check in ((prompt, "settings_equal_exp039_qwen_prompted"), (variant, "no_prompt_variant"),
                         (wrong_set, "questions_are_ntm_set"), (wrong_key, "ntm_questions_key")):
            rc, gate = self._run(m)
            self.assertEqual(rc, 3)
            self.assertFalse(gate["checks"][check], check)


if __name__ == "__main__":
    unittest.main()
