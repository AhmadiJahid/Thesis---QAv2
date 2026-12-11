"""exp-049 (ADR 0055): the MetaQA few-shot pool in its NTM train wording (pool'), its configs and its report.

1. The pool' builder: every-line train alignment (refusals), tracing each pool item to its train line,
   NTM question + same-placeholder masked text + unchanged decomposition, and the kept-vanilla fallback.
2. The committed pool' manifest and overlap checks (89/89 traced, 0 kept vanilla, 0 overlap; no text).
3. On the real data, when present: pool' rebuilds to the pinned sha256.
4. Config identity: each pool' decode config = its vanilla-pool base except few_shot_pool_key.
5. The report: 9-test primary family with Holm, baseline checks, vanilla check, gap, strata.
6. run.sh (bash syntax, steps, decoder frozen at exp-048's decode commit, baseline_inputs, decode gate)
   and the notebook (no runtime release call; Drive mount skipped when mounted; venv reuse).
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

from build_metaqa_ntm_pool import build_pool, check_alignment, dump_pool, masked_from_line  # noqa: E402
from exp049_report import (check_baseline, gap_closed, primary_family, reproducibility_control,  # noqa: E402
                           secondary_paired, strata_tables)
from metaqa_arm_report import score_arm  # noqa: E402
from run_config import load_paths, resolve_path  # noqa: E402

CONFIGS = REPO_ROOT / "configs"
EXP = REPO_ROOT / "experiments" / "exp-049"
RUN_SH = (EXP / "run.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
NOTEBOOK = REPO_ROOT / "notebooks" / "exp-049_metaqa_ntm_pool_colab.ipynb"
STAGES = ["raw", "repaired", "exp046_r"]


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


def _cfg(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def _differing_keys(a: dict, b: dict) -> set:
    keys = {k for k in set(a) | set(b) if not k.startswith("_")}
    return {k for k in keys if a.get(k) != b.get(k)}


def _bash_fn(name: str) -> str:
    start = RUN_SH.index(f"{name}() {{")
    return RUN_SH[start: RUN_SH.index("\nPYEOF\n}\n", start) + 8]


def _pool_fixture():
    """A 1-item-per-hop pool and 3-line train files per hop."""
    van = {h: [f"who directed [Movie {h}{i}]\tP{i}" for i in range(3)] for h in (1, 2, 3)}
    ntm = {h: [f"Who led the film [Movie {h}{i}]\tP{i}" for i in range(3)] for h in (1, 2, 3)}
    pool = {f"{h}hop": [{"question": f"who directed Movie {h}1", "masked": "who directed [MOVIE]",
                         "decomposition": f"1. Who directed Movie {h}1?"}] for h in (1, 2, 3)}
    pool["note"] = "kept"
    return pool, van, ntm


class PoolBuilderTest(unittest.TestCase):
    def test_pool_prime_items(self) -> None:
        pool, van, ntm = _pool_fixture()
        new, rec = build_pool(pool, van, ntm)
        it = new["2hop"][0]
        self.assertEqual(it["question"], "Who led the film Movie 21")
        self.assertEqual(it["masked"], "Who led the film [MOVIE]")
        self.assertEqual(it["decomposition"], pool["2hop"][0]["decomposition"])
        self.assertEqual(new["note"], "kept")
        self.assertEqual(rec["2"]["ntm_wording"], 1)
        self.assertEqual(rec["2"]["kept_vanilla"], 0)
        self.assertEqual(rec["2"]["items_detail"][0]["train_line_0based"], 1)
        self.assertFalse(rec["2"]["items_detail"][0]["ntm_text_equal_vanilla_normalised"])
        self.assertNotIn("Movie 2", json.dumps(rec))   # hashes and counts only, no text

    def test_kept_vanilla_is_counted_not_dropped(self) -> None:
        pool, van, ntm = _pool_fixture()
        pool["1hop"][0]["question"] = "a question in no train line"
        pool["3hop"][0]["masked"] = "who directed [PERSON] [MOVIE]"
        van[2].append(van[2][1])                       # two matching lines ...
        ntm[2].append("another wording [Movie 21]\tP1")  # ... with different NTM wordings
        new, rec = build_pool(pool, van, ntm)
        for h in ("1", "2", "3"):
            self.assertEqual(rec[h]["kept_vanilla"], 1, h)
            self.assertEqual(new[f"{h}hop"][0]["question"], pool[f"{h}hop"][0]["question"])
        self.assertIn("no vanilla train line", rec["1"]["kept_vanilla_reasons"][0])
        self.assertIn("different NTM wordings", rec["2"]["kept_vanilla_reasons"][0])
        self.assertIn("placeholder", rec["3"]["kept_vanilla_reasons"][0])

    def test_masked_construction_must_match(self) -> None:
        pool, van, ntm = _pool_fixture()
        pool["1hop"][0]["masked"] = "who is the director of [MOVIE]"
        _, rec = build_pool(pool, van, ntm)
        self.assertEqual(rec["1"]["kept_vanilla"], 1)
        self.assertEqual(masked_from_line(" a [b c] d ", "[MOVIE]"), "a [MOVIE] d")

    def test_alignment_refusals(self) -> None:
        _, van, ntm = _pool_fixture()
        self.assertEqual(check_alignment(van[1], ntm[1])["answers_equal"], 3)
        for bad in (ntm[1][:2], [ntm[1][0], "x [Movie 11]\tOTHER", ntm[1][2]],
                    [ntm[1][0], "x [Movie 99]\tP1", ntm[1][2]], [ntm[1][0], "x [Movie 11] [y]\tP1", ntm[1][2]]):
            with self.assertRaises(SystemExit):
                check_alignment(van[1], bad)

    def test_dump_is_lf_and_deterministic(self) -> None:
        pool, _, _ = _pool_fixture()
        b = dump_pool(pool)
        self.assertNotIn(b"\r\n", b)
        self.assertEqual(b, dump_pool(json.loads(b.decode("utf-8"))))


class CommittedArtifactsTest(unittest.TestCase):
    def test_pool_manifest(self) -> None:
        m = json.loads((EXP / "pool_ntm_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["totals"]["items"], 89)
        self.assertEqual(m["totals"]["ntm_wording"], 89)
        self.assertEqual(m["totals"]["kept_vanilla"], 0)
        self.assertEqual(m["totals"]["decompositions_unchanged"], 89)
        self.assertEqual([m["hops"][h]["items"] for h in "123"], [27, 31, 31])
        self.assertEqual(m["output_sha256"], _cfg("metaqa_pool_ntm_train.json")["output_sha256"])
        for h, n in (("1", 96106), ("2", 118980), ("3", 114196)):
            a = m["train_alignment"][h]
            self.assertEqual((a["lines"], a["answers_equal"], a["topic_entity_equal"]), (n, n, n))
        self.assertTrue(all(d["train_lines_matching"] == 1 for h in "123" for d in m["hops"][h]["items_detail"]))
        self.assertNotIn('"question":', json.dumps(m))   # no text field

    def test_overlap_checks(self) -> None:
        o = json.loads((EXP / "overlap_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(set(o["overlap"].values()), {0})
        self.assertEqual(o["pool_prime"]["questions"], 89)
        self.assertTrue(o["pool_prime"]["same_items_and_decompositions_as_vanilla_pool"])
        self.assertEqual(o["pool_prime"]["sha256"], _cfg("metaqa_pool_ntm_train.json")["output_sha256"])

    def test_pins_match_earlier_experiments(self) -> None:
        from exp045_exemplar_check import TRAIN_SHA256
        c = _cfg("metaqa_pool_ntm_train.json")
        self.assertEqual({int(h): v["sha256"] for h, v in c["vanilla_train"].items()}, TRAIN_SHA256)
        e48 = _cfg("metaqa_eval_set_ntm250.json")["paraphrase"]["source"]
        self.assertEqual(c["ntm_source"]["revision"], e48["revision"])
        self.assertEqual(c["ntm_source"]["url"], e48["url"])
        self.assertIn(c["ntm_source"]["revision"], RUN_SH)

    def test_pool_prime_rebuilds_on_real_data(self) -> None:
        paths = load_paths("paths.json")
        data = Path(paths["data_root_resolved"])
        need = [resolve_path(paths["datasets"][k], data) / f"{h}-hop" / s / "qa_train.txt"
                for k, s in (("metaqa_vanilla_dir", "vanilla"), ("metaqa_ntm_dir", "ntm")) for h in (1, 2, 3)]
        if not all(p.exists() for p in need):
            self.skipTest("MetaQA train files not present")
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_metaqa_ntm_pool.py"),
                                "--manifest", str(Path(t) / "m.json")], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = json.loads((Path(t) / "m.json").read_text(encoding="utf-8"))
        self.assertEqual(got, json.loads((EXP / "pool_ntm_manifest.json").read_text(encoding="utf-8")))


class ConfigTest(unittest.TestCase):
    def test_decode_configs_differ_only_in_the_pool(self) -> None:
        for new, base in (("decomposer_metaqa_ntm250_poolntm.json", "decomposer_metaqa_ntm250.json"),
                          ("decomposer_metaqa_eval250_poolntm.json", "decomposer_metaqa_eval250.json")):
            a, b = _cfg(new), _cfg(base)
            self.assertEqual(_differing_keys(a, b), {"few_shot_pool_key"}, new)
            self.assertEqual(a["few_shot_pool_key"], _cfg("metaqa_pool_ntm_train.json")["output_pool_key"])
            self.assertEqual(a["masking_config"], "masking.json")

    def test_paths_and_masking(self) -> None:
        p = _cfg("paths.json")["repo"]
        self.assertTrue(p["few_shot_decompositions_ntm_train"].startswith("../thesis-qav2-data/"))  # data, not git
        self.assertEqual(p["few_shot_decompositions"], "few_shot/few_shot_decompositions.json")
        # the query masker's corpus still names the vanilla pool: query masking is exp-048's
        self.assertIn("few_shot/few_shot_decompositions.json", _cfg("masking.json")["corpus_repo_paths"])

    def test_report_baselines(self) -> None:
        c, e48 = _cfg("exp049_report.json"), _cfg("exp048_report.json")
        for st in STAGES:
            self.assertEqual(c["baselines"][f"van_{st}"]["analysis_sha256_lf"], e48["vanilla_arms"][st]["analysis_sha256_lf"])
            self.assertEqual(c["baselines"][f"van_{st}"]["path"], e48["descriptive_arms"][st]["path"])
            m = json.loads((REPO_ROOT / c["baselines"][f"ntm_{st}"]["metrics"]).read_text(encoding="utf-8"))
            node = m
            for k in c["baselines"][f"ntm_{st}"]["path"]:
                node = node[k]
            self.assertEqual(node["all"]["n"], 750)
        self.assertEqual(c["stages"], STAGES)


def _arm(d: Path, gold: dict, correct) -> None:
    d.mkdir(parents=True, exist_ok=True)
    succ = [{"question": q, "kg_results": sorted(gold[q][1]) if correct(q) else ["wrong"]} for q in gold]
    (d / "success.json").write_text(json.dumps(succ), encoding="utf-8")
    (d / "compile_fail.json").write_text("[]", encoding="utf-8")
    (d / "exec_fail.json").write_text("[]", encoding="utf-8")


def _idx(q: str) -> int:
    return int(q.split("_")[1])


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gold = {s: {f"{s}{h}_{i}": (h, {"a"}) for h in (1, 2, 3) for i in range(250)} for s in ("ntm", "van")}

    def qset(self, s, h):
        return [q for q in self.gold[s] if h == "all" or self.gold[s][q][0] == h]

    def _scored(self, s, n_correct):
        with tempfile.TemporaryDirectory() as t:
            _arm(Path(t), self.gold[s], lambda q: _idx(q) < n_correct)
            return score_arm(Path(t), self.gold[s])

    def test_primary_family(self) -> None:
        scored = {f"ntm_{st}": self._scored("ntm", 150) for st in STAGES}
        base = {f"ntm_{st}": self._scored("ntm", 100) for st in STAGES}
        fam = primary_family(STAGES, scored, base, self.qset, 42, 200, 0.05)
        self.assertTrue(fam["complete"])
        self.assertEqual(fam["family_size"], 9)
        t = fam["tests"][0]
        self.assertEqual((t["only_a"], t["only_b"], t["gain_count"]), (50, 0, 50))
        self.assertEqual(t["verdict"], "pool' higher")
        self.assertLessEqual(t["mcnemar_exact_p"], t["holm_p"])
        del base["ntm_exp046_r"]
        fam = primary_family(STAGES, scored, base, self.qset, 42, 200, 0.05)
        self.assertFalse(fam["complete"])
        self.assertIsNone(fam["tests"][0]["holm_p"])

    def test_verdicts_lower_and_none(self) -> None:
        scored = {"ntm_raw": self._scored("ntm", 100), "ntm_repaired": self._scored("ntm", 101),
                  "ntm_exp046_r": self._scored("ntm", 100)}
        base = {"ntm_raw": self._scored("ntm", 150), "ntm_repaired": self._scored("ntm", 100),
                "ntm_exp046_r": self._scored("ntm", 100)}
        fam = primary_family(STAGES, scored, base, self.qset, 42, 200, 0.05)
        v = {(t["stage"], t["hop"]): t["verdict"] for t in fam["tests"]}
        self.assertEqual(v[("raw", 1)], "pool' lower")
        self.assertEqual(v[("repaired", 1)], "no significant difference")
        self.assertEqual(v[("exp046_r", 2)], "no significant difference")

    def test_baseline_check(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            gold = self.gold["ntm"]
            _arm(d, gold, lambda q: True)
            scored = score_arm(d, gold)
            pin = {"metrics": "experiments/exp-048/metrics.json", "path": ["per_arm", "raw"],
                   "analysis_sha256_lf": {f: hashlib.sha256((d / f).read_bytes()).hexdigest()
                                          for f in ("success.json", "compile_fail.json", "exec_fail.json")}}
            with self.assertRaises(SystemExit) as cm:     # 250/hop != exp-048 raw's committed 77/93/148
                check_baseline("ntm_raw", d, pin, scored, lambda h: self.qset("ntm", h))
            self.assertIn("EM count", str(cm.exception))
            pin["analysis_sha256_lf"]["success.json"] = "0" * 64
            with self.assertRaises(SystemExit) as cm:
                check_baseline("ntm_raw", d, pin, scored, lambda h: self.qset("ntm", h))
            self.assertIn("sha256", str(cm.exception))

    def test_gap_vanilla_check_and_strata(self) -> None:
        scored = {"ntm_raw": self._scored("ntm", 120), "van_raw": self._scored("van", 190)}
        base = {"ntm_raw": self._scored("ntm", 100), "van_raw": self._scored("van", 200)}
        gap = gap_closed(["raw"], scored, base, self.qset)
        g = gap["raw"]["1"]
        self.assertEqual((g["gap_count"], g["closed_count"], g["closed_share"]), (100, 20, 0.2))
        van = secondary_paired("van", ["raw"], scored, base, self.qset, 42, 200, 0.05)
        self.assertEqual(van["raw"]["all"]["gain_count"], -30)
        strata = {h: ["unchanged"] * 50 + ["changed_new_wording"] * 200 for h in ("1", "2", "3")}
        tab = strata_tables(strata, ["raw"], scored, base, self.qset)
        self.assertEqual(tab["unchanged"]["1"]["raw"]["gain_count"], 0)
        self.assertEqual(tab["changed_new_wording"]["all"]["raw"]["gain_count"], 60)
        self.assertEqual(tab["changed_train_wording"]["all"]["n"], 0)


    def test_reproducibility_control(self) -> None:
        scored = {"ntm_raw": self._scored("ntm", 120)}
        base = {"ntm_raw": self._scored("ntm", 100)}
        preview = {"sets": {"ntm": {"1": {"prompt_identical_items_0based": [0, 110, 200]},
                                    "2": {"prompt_identical_items_0based": []}, "3": {}}}}
        rc = reproducibility_control(preview, scored, base, self.qset)
        self.assertEqual(rc["ntm"]["1"], {"n_prompt_identical": 3, "pool_only": 1, "baseline_only": 0})
        self.assertEqual(rc["ntm"]["2"]["n_prompt_identical"], 0)
        self.assertNotIn("3", rc["ntm"])
        self.assertNotIn("van", rc)


class RunShAndNotebookTest(unittest.TestCase):
    def test_steps(self) -> None:
        for step in ("eval_set", "retrieval_preview", "smoke", "decode_ntm", "decode_van", "ce_raw_ntm|ce_raw_van",
                     "repair_ntm|repair_van", "ce_repaired_ntm|ce_repaired_van", "ce_r_ntm|ce_r_van",
                     "baseline_inputs", "report", "cpu_after_gpu"):
            self.assertIn(f"\n  {step})", RUN_SH, step)
        self.assertIn("[ntm]=decomposer_metaqa_ntm250_poolntm.json [van]=decomposer_metaqa_eval250_poolntm.json", RUN_SH)
        self.assertIn('--config "${DECODE_CFG[$1]}" \\\n      --seed 42 --quantization 4bit --output-root', RUN_SH)
        self.assertIn("metaqa_kg_eval_r.json", RUN_SH)
        self.assertNotIn("single_lookup", RUN_SH)
        self.assertEqual(RUN_SH.split("EXP046_FROZEN=")[1].split("\n")[0].strip(), "7f9841a817a8657caed019d2f975f74bc2de4c3e")
        # the decode path is frozen at exp-048's decode commit = the commit exp-048's notebook pins
        e48 = json.loads((REPO_ROOT / "notebooks" / "exp-048_metaqa_ntm_colab.ipynb").read_text(encoding="utf-8"))
        pin48 = "".join(e48["cells"][1]["source"]).split('os.environ.get("EXP048_COMMIT", "')[1].split('"')[0]
        self.assertEqual(RUN_SH.split("EXP048_DECODE_COMMIT=")[1].split("\n")[0].strip(), pin48)
        for f in ("components/decomposer", "src", "configs/masking.json", "requirements.txt",
                  "few_shot/few_shot_decompositions.json"):
            self.assertIn(f, RUN_SH.split("DECODER_FILES=(")[1].split(")")[0])

    @unittest.skipUnless(BASH, "no working bash")
    def test_bash_syntax(self) -> None:
        r = subprocess.run([BASH, "-n"], input=RUN_SH, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_decoder_is_frozen_at_exp048s_decode_commit(self) -> None:
        commit = RUN_SH.split("EXP048_DECODE_COMMIT=")[1].split("\n")[0].strip()
        if subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=REPO_ROOT).returncode != 0:
            self.skipTest("exp-048 decode commit not in this clone")
        files = RUN_SH.split("DECODER_FILES=(")[1].split(")")[0].split()
        r = subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", *files], cwd=REPO_ROOT)
        self.assertEqual(r.returncode, 0)

    @unittest.skipUnless(BASH, "no working bash")
    def test_baseline_inputs_copies_and_skips(self) -> None:
        step = RUN_SH[RUN_SH.index("\n  baseline_inputs)") + 1: RUN_SH.index("\n  report)")]
        body = step.split(")\n", 1)[1].rsplit(";;", 1)[0]
        with tempfile.TemporaryDirectory() as t:
            e48 = Path(t) / "e48"
            for rel in ("raw/ce", "repaired/ce", "exp046_r/ce", "vanilla/raw", "vanilla/repaired"):
                a = e48 / rel / "analysis"
                a.mkdir(parents=True)
                for f in ("success.json", "compile_fail.json", "exec_fail.json"):
                    (a / f).write_text(rel, encoding="utf-8")
            script = (f'set -euo pipefail\nR="{Path(t).as_posix()}/R"\nlog() {{ echo "$*"; }}\n'
                      f'EXP048_RUNS="{e48.as_posix()}"\n' + body)
            r = subprocess.run([BASH, "-c", script], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("NOT available: baseline van_exp046_r", r.stdout)
            got = (Path(t) / "R" / "baseline" / "ntm_exp046_r" / "analysis" / "success.json").read_text(encoding="utf-8")
            self.assertEqual(got, "exp046_r/ce")
            got = (Path(t) / "R" / "baseline" / "van_raw" / "analysis" / "success.json").read_text(encoding="utf-8")
            self.assertEqual(got, "vanilla/raw")
            r = subprocess.run([BASH, "-c", script], capture_output=True, text=True)
            self.assertIn("already present", r.stdout)

    def test_notebook(self) -> None:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        src = "\n".join("".join(c["source"]) for c in code)
        for step in ("eval_set", "retrieval_preview", "smoke", "decode_ntm", "decode_van"):
            self.assertIn(f'run_step("{step}")', src)
        for needle in ("launch_sha.txt", "colab_setup_data.py", "EXP049_COMMIT", "/content/drive/MyDrive/thesis-exp-049",
                       'os.environ["MPLBACKEND"] = "Agg"', "finally:", "finalize(RUN_ERROR)", "--parts metaqa",
                       "decode_gate.json", "fetch -q origin {SHA}", "experiments/exp-049/run.sh",
                       '/content/venv313_exp048', "REQUIREMENTS_SHA256_LF_EXP048", "EXP049_RUN_VAN",
                       'if not os.path.isdir("/content/drive/MyDrive"):\n        from google.colab import drive'):
            self.assertIn(needle, src)
        # the runtime is never released by the notebook (the owner decides), in code or text
        self.assertNotIn("unassign(", NOTEBOOK.read_text(encoding="utf-8"))
        self.assertNotIn("from google.colab import runtime", src)
        self.assertNotIn("userdata", src)
        self.assertNotIn("runs/exp-048", src)
        for c in code:
            compile("".join(c["source"]), "<cell>", "exec")
        pin = "".join(code[0]["source"]).split('os.environ.get("EXP049_COMMIT", "')[1].split('"')[0]
        self.assertTrue(pin == "__PIN__" or (len(pin) == 40 and all(ch in "0123456789abcdef" for ch in pin)), pin)
        # the reuse rule: the pinned requirements sha is the LF sha of requirements.txt at exp-048's decode commit
        want = "".join(code[0]["source"]).split('REQUIREMENTS_SHA256_LF_EXP048 = "')[1].split('"')[0]
        commit = RUN_SH.split("EXP048_DECODE_COMMIT=")[1].split("\n")[0].strip()
        blob = subprocess.run(["git", "show", f"{commit}:requirements.txt"], cwd=REPO_ROOT, capture_output=True)
        if blob.returncode == 0:
            self.assertEqual(hashlib.sha256(blob.stdout.replace(b"\r\n", b"\n")).hexdigest(), want)


@unittest.skipUnless(BASH, "no working bash")
class DecodeGateTest(unittest.TestCase):
    """decode_gate on a synthetic decode built from exp-039 qwen_prompted's recorded snapshot."""

    def _run(self, set_name="ntm", mutate=None) -> tuple[int, dict]:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        cfg = json.loads((REPO_ROOT / "experiments/exp-039/run_configs/qwen_prompted.json").read_text(encoding="utf-8"))
        qdir = {"ntm": "ntm250", "van": "eval250"}[set_name]
        cfg["questions_template_key"] = f"metaqa_{qdir}_questions_template"
        cfg["shared_config"] = f"/x/configs/decomposer_metaqa_{qdir}_poolntm.json"
        cfg["git"] = {"commit": head, "dirty": False}
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            rows = []
            for h in (1, 2, 3):
                qs = [f"q {h} {i}" for i in range(250)]
                f = data / "metaqa" / qdir / f"refined_{h}hop.txt"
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
            decl = RUN_SH[RUN_SH.index("declare -A DECODE_CFG"): RUN_SH.index("# exp-048's decode commit")]
            script = f'PY="{Path(sys.executable).as_posix()}"\n' + decl + _bash_fn("decode_gate") + \
                f'\ndecode_gate "{d.as_posix()}" {set_name} "{data.as_posix()}"\n'
            r = subprocess.run([BASH, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True)
            gate = json.loads((t / "runs" / "decode" / "decode_gate.json").read_text(encoding="utf-8"))
        return r.returncode, gate

    def _pool_present(self) -> bool:
        p = REPO_ROOT / _cfg("paths.json")["repo"]["few_shot_decompositions_ntm_train"]
        return p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == _cfg("metaqa_pool_ntm_train.json")["output_sha256"]

    def test_exp039_settings_with_pool_prime_pass(self) -> None:
        if not self._pool_present():
            self.skipTest("pool' not built on this machine")
        for s in ("ntm", "van"):
            rc, gate = self._run(s)
            self.assertEqual(rc, 0, gate)
            self.assertTrue(gate["ok"])

    def test_changed_settings_set_or_pool_config_fail(self) -> None:
        def prompt(cfg, rows):
            cfg["prompt_sha256"] = "0" * 64

        def variant(cfg, rows):
            cfg["prompt_variant"] = {"name": "single_lookup_v1"}

        def wrong_set(cfg, rows):
            rows[0]["question"] = "another question"

        def wrong_key(cfg, rows):
            cfg["questions_template_key"] = "metaqa_eval250_questions_template"

        def vanilla_pool(cfg, rows):
            cfg["shared_config"] = "/x/configs/decomposer_metaqa_ntm250.json"
        for m, check in ((prompt, "settings_equal_exp039_qwen_prompted"), (variant, "no_prompt_variant"),
                         (wrong_set, "questions_are_the_set"), (wrong_key, "questions_key"),
                         (vanilla_pool, "shared_config_is_the_pool_prime_config")):
            rc, gate = self._run("ntm", m)
            self.assertEqual(rc, 3)
            self.assertFalse(gate["checks"][check], check)


if __name__ == "__main__":
    unittest.main()
