"""exp-047 (ADR 0053): the fresh MetaQA sample, its configs and its report.

1. The builder's optional exclusion: without it the draw is unchanged; with it the drawn lines share
   no line and no normalised text with the excluded set; the draw is deterministic per seed.
2. The committed manifests: fresh vs eval250 share 0 lines per hop and 0 question hashes; the
   committed overlap check records 0 with eval250 and 0 with the few-shot pool.
3. On the real data, when present: exp-039's manifest and exp-047's manifest both reproduce.
4. Config identity: every fresh-set config equals its exp-039/045 counterpart except the eval-set keys.
5. The report's family logic on synthetic arms.
6. run.sh (bash syntax, steps, the exp-046 placeholder), its decode gate on a synthetic decode, and the notebook.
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

from build_metaqa_eval_set import draw, load_exclusion, normalize_text, parse_line  # noqa: E402
from exp047_report import build_family  # noqa: E402
from prompt_variants import normalize_question  # noqa: E402
from run_config import load_paths, resolve_path  # noqa: E402
from seeding import new_rng  # noqa: E402

CONFIGS = REPO_ROOT / "configs"
FRESH_MANIFEST = REPO_ROOT / "experiments" / "exp-047" / "eval_set_manifest.json"
EVAL250_MANIFEST = REPO_ROOT / "experiments" / "exp-039" / "eval_set_manifest.json"
EXP = REPO_ROOT / "experiments" / "exp-047"
RUN_SH = (EXP / "run.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
NOTEBOOK = REPO_ROOT / "notebooks" / "exp-047_metaqa_fresh_colab.ipynb"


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
    """Non-comment keys whose values differ (or exist on one side only)."""
    keys = {k for k in set(a) | set(b) if not k.startswith("_")}
    return {k for k in keys if a.get(k) != b.get(k)}


def _synthetic_lines(n: int, prefix: str) -> list[str]:
    return [f"what films did [{prefix} person {i}] act in\tfilm {i}|film {i}b" for i in range(n)]


class BuilderExclusionTest(unittest.TestCase):
    def test_no_exclusion_is_the_old_draw(self) -> None:
        lines = _synthetic_lines(300, "p") + ["what films did [p person 5] act in\tother"]  # one repeated text
        old, n_dup = draw(lines, 40, new_rng(42))
        same, _ = draw(lines, 40, new_rng(42), exclude=None)
        self.assertEqual(old, same)
        self.assertEqual(n_dup, 2)  # both lines of the repeated text leave the pool
        self.assertNotIn(5, old)
        self.assertNotIn(300, old)

    def test_exclusion_gives_disjoint_deterministic_draw(self) -> None:
        lines = _synthetic_lines(400, "p")
        first, _ = draw(lines, 100, new_rng(42))
        texts = {normalize_text(parse_line(lines[i])[0]) for i in first}
        ex = set(first)

        def rule(i: int, q: str) -> bool:
            return i in ex or normalize_text(q) in texts
        fresh_a, _ = draw(lines, 100, new_rng(47), exclude=rule)
        fresh_b, _ = draw(lines, 100, new_rng(47), exclude=rule)
        self.assertEqual(fresh_a, fresh_b)
        self.assertFalse(set(fresh_a) & ex)
        self.assertFalse({normalize_text(parse_line(lines[i])[0]) for i in fresh_a} & texts)
        fresh_c, _ = draw(lines, 100, new_rng(48), exclude=rule)
        self.assertNotEqual(fresh_a, fresh_c)

    def test_text_exclusion_catches_a_case_variant_on_another_line(self) -> None:
        lines = _synthetic_lines(10, "p") + ["WHAT films did [P person 3]  act in\tx"]
        texts = {normalize_text(parse_line(lines[3])[0])}
        picked, _ = draw(lines, 9, new_rng(1), exclude=lambda i, q: normalize_text(q) in texts)
        self.assertNotIn(3, picked)
        self.assertNotIn(10, picked)
        self.assertEqual(normalize_text("A  [B] c"), normalize_question("A  [B] c"))

    def test_load_exclusion_checks_the_manifest_against_the_source(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            hops = (1, 2)
            man = {"hops": {}}
            for h in hops:
                lines = _synthetic_lines(50, f"h{h}")
                raw = "".join(ln + "\n" for ln in lines).encode("utf-8")
                f = src / f"{h}-hop" / "vanilla" / "qa_test.txt"
                f.parent.mkdir(parents=True)
                f.write_bytes(raw)
                idx = [1, 7, 30]
                man["hops"][str(h)] = {
                    "source_sha256": hashlib.sha256(raw).hexdigest(), "line_indices_0based": idx,
                    "question_sha256": [hashlib.sha256(parse_line(lines[i])[0].encode()).hexdigest() for i in idx]}
            mp = src / "manifest.json"
            mp.write_text(json.dumps(man), encoding="utf-8")
            _, by_hop, texts = load_exclusion(mp, src, hops)
            self.assertEqual(by_hop, {1: {1, 7, 30}, 2: {1, 7, 30}})
            self.assertEqual(len(texts), 6)
            man["hops"]["2"]["question_sha256"][0] = "0" * 64
            mp.write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaises(SystemExit):
                load_exclusion(mp, src, hops)


class CommittedManifestTest(unittest.TestCase):
    def test_fresh_and_eval250_are_disjoint(self) -> None:
        fresh = json.loads(FRESH_MANIFEST.read_text(encoding="utf-8"))
        ev = json.loads(EVAL250_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(fresh["seed"], 47)
        self.assertEqual(fresh["seed"], _cfg("metaqa_eval_set_fresh250.json")["seed"])
        fq, eq = set(), set()
        for h in ("1", "2", "3"):
            a, b = fresh["hops"][h], ev["hops"][h]
            self.assertEqual(a["source_sha256"], b["source_sha256"])
            self.assertEqual(len(a["line_indices_0based"]), 250)
            self.assertEqual(len(set(a["line_indices_0based"]) & set(b["line_indices_0based"])), 0)
            self.assertEqual(a["overlap_with_exclude_manifest_lines"], 0)
            self.assertEqual(a["overlap_with_exclude_manifest_question_texts"], 0)
            fq |= set(a["question_sha256"])
            eq |= set(b["question_sha256"])
        self.assertEqual(len(fq), 750)
        self.assertEqual(len(fq & eq), 0)

    def test_committed_overlap_checks_are_zero(self) -> None:
        o = json.loads((REPO_ROOT / "experiments" / "exp-047" / "overlap_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(o["manifests"]["line_overlap_per_hop"], {"1": 0, "2": 0, "3": 0})
        self.assertEqual(o["manifests"]["question_sha256_overlap"], 0)
        self.assertEqual(o["few_shot_pool"]["overlap_with_fresh"], 0)
        self.assertEqual(o["few_shot_pool"]["pool_questions"], 89)
        self.assertEqual(o["text_overlap_fresh_vs_eval250"], 0)


class RealDataReproductionTest(unittest.TestCase):
    """Skipped without the data folder (the pinned vanilla qa_test.txt files)."""

    def setUp(self) -> None:
        paths = load_paths("paths.json")
        self.src = resolve_path(paths["datasets"]["metaqa_vanilla_dir"], Path(paths["data_root_resolved"]))
        if not all((self.src / f"{h}-hop" / "vanilla" / "qa_test.txt").exists() for h in (1, 2, 3)):
            self.skipTest("vanilla MetaQA test files not present")

    def _lines(self, h: int) -> list[str]:
        raw = (self.src / f"{h}-hop" / "vanilla" / "qa_test.txt").read_bytes().decode("utf-8")
        return [ln for ln in raw.splitlines() if ln.strip()]

    def test_exp039_manifest_reproduces_without_exclusion(self) -> None:
        ev = json.loads(EVAL250_MANIFEST.read_text(encoding="utf-8"))
        rng = new_rng(42)
        for h in (1, 2, 3):
            picked, _ = draw(self._lines(h), 250, rng)
            self.assertEqual(picked, ev["hops"][str(h)]["line_indices_0based"])

    def test_exp047_manifest_reproduces_with_exclusion(self) -> None:
        fresh = json.loads(FRESH_MANIFEST.read_text(encoding="utf-8"))
        _, by_hop, texts = load_exclusion(EVAL250_MANIFEST, self.src, (1, 2, 3))
        rng = new_rng(47)
        for h in (1, 2, 3):
            ex = by_hop[h]
            picked, _ = draw(self._lines(h), 250, rng, exclude=lambda i, q: i in ex or normalize_text(q) in texts)
            self.assertEqual(picked, fresh["hops"][str(h)]["line_indices_0based"])


class ConfigIdentityTest(unittest.TestCase):
    def test_decoder_config_is_exp039s_except_the_question_file(self) -> None:
        a, b = _cfg("decomposer_metaqa_fresh250.json"), _cfg("decomposer_metaqa_eval250.json")
        self.assertEqual(_differing_keys(a, b), {"questions_template_key"})
        self.assertEqual(a["questions_template_key"], "metaqa_fresh250_questions_template")
        self.assertNotIn("prompt_variant", a)

    def test_scoring_configs_differ_only_in_the_eval_set(self) -> None:
        pairs = {
            ("answer_accuracy_metaqa_fresh250.json", "answer_accuracy_metaqa_eval250.json"):
                {"questions_template_key", "answers_template_key"},
            ("metaqa_compile_execute_fresh250.json", "metaqa_compile_execute_eval250.json"):
                {"answer_accuracy_config", "run_subdir"},
            ("metaqa_compile_execute_fresh250_entnorm.json", "metaqa_compile_execute_eval250_entnorm.json"):
                {"answer_accuracy_config", "run_subdir"},
            ("metaqa_gold_path_check_fresh250.json", "metaqa_gold_path_check_eval250.json"):
                {"questions_template_key", "answers_template_key", "topics_template_key", "run_subdir"},
            ("metaqa_eval_set_fresh250.json", "metaqa_eval_set.json"):
                {"seed", "output_dir_key", "exclude_manifest"},
        }
        for (fresh, orig), want in pairs.items():
            self.assertEqual(_differing_keys(_cfg(fresh), _cfg(orig)), want, fresh)

    def test_fresh_path_keys_resolve_to_the_fresh_folder(self) -> None:
        ds = _cfg("paths.json")["datasets"]
        for k in ("questions", "answers", "topics"):
            self.assertEqual(ds[f"metaqa_fresh250_{k}_template"], ds[f"metaqa_eval250_{k}_template"].replace("eval250", "fresh250"))
        self.assertEqual(ds["metaqa_fresh250_dir"], "metaqa/fresh250")


class ReportFamilyTest(unittest.TestCase):
    """build_family on synthetic arms; the eval250 references are the committed exp-043/045 metrics."""

    def setUp(self) -> None:
        self.cfg = _cfg("exp047_report.json")
        self.qs = {h: [f"q{h}_{i}" for i in range(250)] for h in (1, 2, 3)}
        raw = {q: {"em": 0.0} for h in self.qs for q in self.qs[h]}
        repaired = {q: {"em": 1.0 if int(q.split("_")[1]) < 40 else 0.0} for q in raw}
        self.scored = {"raw": raw, "repaired": repaired, "repaired_norm": dict(repaired)}

    def qset(self, hop):
        return [q for h in (1, 2, 3) if hop in ("all", h) for q in self.qs[h]]

    def _fixes(self, exp046_status: str) -> list:
        fx = json.loads(json.dumps(self.cfg["fixes"]))
        fx[2]["status"] = exp046_status
        return fx

    def test_pending_exp046_leaves_holm_unreported(self) -> None:
        fam = build_family(self._fixes("pending"), self.scored, self.qset, 42, 200, 0.05)
        self.assertFalse(fam["complete"])
        self.assertTrue(all(t["holm_p"] is None for t in fam["tests"]))

    def test_complete_family_and_verdicts(self) -> None:
        fam = build_family(self._fixes("not_merged"), self.scored, self.qset, 42, 200, 0.05)
        self.assertTrue(fam["complete"])
        # eval250 gains: repair +74/+57/+28, normaliser +7/0/+1 -> 5 tests; normaliser hop 2 outside
        self.assertEqual(fam["family_size"], 5)
        self.assertEqual([(t["fix"], t["hop"]) for t in fam["outside_family_eval250_gain_zero"]], [("normaliser", 2)])
        rep = [t for t in fam["tests"] if t["fix"] == "repair"]
        self.assertTrue(all(t["replicated"] and t["only_a"] == 40 and t["only_b"] == 0 for t in rep))
        norm = [t for t in fam["tests"] if t["fix"] == "normaliser"]
        self.assertTrue(all(t["verdict"] == "opposite sign or zero" for t in norm))

    def test_a_missing_arm_makes_the_family_partial(self) -> None:
        scored = {k: v for k, v in self.scored.items() if k != "repaired_norm"}
        fam = build_family(self._fixes("not_merged"), scored, self.qset, 42, 200, 0.05)
        self.assertFalse(fam["complete"])
        self.assertTrue(any("skipped" in t for t in fam["tests"]))



class RunShAndNotebookTest(unittest.TestCase):
    def test_steps_and_placeholder(self) -> None:
        for step in ("eval_set", "smoke", "decode", "oracle", "ce_raw", "repair", "ce_repaired", "ce_repaired_norm",
                     "ce_exp046", "report", "cpu_after_gpu"):
            self.assertIn(f"\n  {step})", RUN_SH, step)
        self.assertIn("PLACEHOLDER", RUN_SH)
        self.assertIn("--config metaqa_eval_set_fresh250.json", RUN_SH)
        self.assertIn("DECODE_CFG=decomposer_metaqa_fresh250.json", RUN_SH)
        self.assertNotIn("single_lookup", RUN_SH)
        # exp-039's qwen_prompted argv, with the fresh config
        self.assertIn('--model qwen3_5_9b --config "$DECODE_CFG" \\\n        --seed 42 --quantization 4bit --output-root', RUN_SH)

    @unittest.skipUnless(BASH, "no working bash")
    def test_bash_syntax(self) -> None:
        r = subprocess.run([BASH, "-n"], input=RUN_SH, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_notebook(self) -> None:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        for step in ("eval_set", "smoke", "decode"):
            self.assertIn(f'run_step("{step}")', src)
        for needle in ("launch_sha.txt", "colab_setup_data.py", "EXP047_COMMIT", "thesis-exp-047",
                       'os.environ["MPLBACKEND"] = "Agg"', "runtime.unassign()", "finally:", "finalize(RUN_ERROR)",
                       "--parts metaqa", "decode_gate.json", "results.sha256", "fetch -q origin {SHA}"):
            self.assertIn(needle, src)
        # no interactive step after the Drive mount: no Colab-secret lookup
        self.assertNotIn("userdata", src)
        self.assertNotIn("exp-045", src.replace("exp-045 launch 1", "").replace("exp-045's decode", "")
                         .replace("exp-045 lesson", "").replace("exp-045 prompt variant", "").replace("exp-039/045", ""))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        for c in code:
            compile("".join(c["source"]), "<cell>", "exec")
        pin = "".join(code[0]["source"]).split('os.environ.get("EXP047_COMMIT", "')[1].split('"')[0]
        self.assertTrue(pin == "__PIN__" or (len(pin) == 40 and all(ch in "0123456789abcdef" for ch in pin)), pin)


@unittest.skipUnless(BASH, "no working bash")
class DecodeGateTest(unittest.TestCase):
    """decode_gate on a synthetic decode built from exp-039 qwen_prompted's recorded snapshot."""

    def _run(self, mutate=None) -> tuple[int, dict]:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        cfg = json.loads((REPO_ROOT / "experiments/exp-039/run_configs/qwen_prompted.json").read_text(encoding="utf-8"))
        cfg["questions_template_key"] = "metaqa_fresh250_questions_template"
        cfg["git"] = {"commit": head, "dirty": False}
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            rows = []
            for h in (1, 2, 3):
                qs = [f"question {h} {i}" for i in range(250)]
                f = data / "metaqa" / "fresh250" / f"refined_{h}hop.txt"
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

    def test_exp039_settings_on_the_fresh_set_pass(self) -> None:
        rc, gate = self._run()
        self.assertEqual(rc, 0, gate)
        self.assertTrue(gate["ok"])

    def test_a_changed_prompt_or_variant_fails(self) -> None:
        def prompt(cfg, rows):
            cfg["prompt_sha256"] = "0" * 64
        def variant(cfg, rows):
            cfg["prompt_variant"] = {"name": "single_lookup_v1"}
        def wrong_set(cfg, rows):
            rows[0]["question"] = "an eval250 question"
        for m, check in ((prompt, "settings_equal_exp039_qwen_prompted"), (variant, "no_prompt_variant"),
                         (wrong_set, "questions_are_fresh_set")):
            rc, gate = self._run(m)
            self.assertEqual(rc, 3)
            self.assertFalse(gate["checks"][check], check)


if __name__ == "__main__":
    unittest.main()
