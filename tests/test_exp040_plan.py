#!/usr/bin/env python3
"""GPU-free checks for exp-040 (raw / uniform / typed masking on the v2 pipeline).

- The arms are exp-020's command with only the retrieval input / mode moved, and the build
  commands are exp-014's with only --mode all, --no-cache and the output paths moved.
- run.sh and the notebook name the same commands and steps the config declares.
- check_retrieval.py: validation, the typed-identity count (600 and subset), and the sha256 pin.
- subset.py: the fixed 50-per-hop evaluation subset (draw, manifest, filter).
- check_health.py: the output-health thresholds (150 rows).
- compare.py: the typed-comparator rule, family sizes, Holm, the hardware control, all on the
  150 subset ids.

Run::

    python -m pytest tests/test_exp040_plan.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "exp-040"
CFG = json.loads((EXP / "config.json").read_text(encoding="utf-8"))
NOTEBOOK = REPO / "notebooks" / "exp-040_masking_v2_colab.ipynb"
RUN_SH = (EXP / "run.sh").read_text(encoding="utf-8")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CR = _load("exp040_check_retrieval", EXP / "check_retrieval.py")
CH = _load("exp040_check_health", EXP / "check_health.py")
SUB = _load("exp040_subset", EXP / "subset.py")
MANIFEST = EXP / "subset_50perhop.json"
SUBSET_IDS = sorted(SUB.manifest_ids(MANIFEST))
# runs/ is gitignored; from a worktree point EXP040_RUNS_ROOT at the checkout's runs/
EXP014_ART = (Path(os.environ.get("EXP040_RUNS_ROOT", REPO / "runs"))
              / "exp-014" / "retrieval" / "s2_pinned600_imbalanced_rerank_top5.jsonl")


def _strip(argv, flags):
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
            continue
        if x in flags:
            skip = True
            continue
        out.append(x)
    return out


class TestOneFactor(unittest.TestCase):
    def test_shared_argv_is_exp020s_minus_input_and_output(self):
        a = CFG["arms"]
        self.assertEqual(_strip(a["exp020_argv"], {"--retrieval-input", "--output-root"}), a["shared_argv"])

    def test_exp020_argv_matches_its_committed_record(self):
        rec = json.loads((REPO / "experiments" / "exp-020" / "config.json").read_text(encoding="utf-8"))
        cmd = rec["step_1_decompose"].split()
        self.assertEqual(cmd[1:], CFG["arms"]["exp020_argv"])

    def test_build_is_exp014s_with_three_changes(self):
        rec = json.loads((REPO / "experiments" / "exp-014" / "config.json").read_text(encoding="utf-8"))
        old_sim, old_rr = (c.split() for c in rec["deliverable_2_commands"])
        new_sim = CFG["retrieval_build"]["similarity_argv"]
        drop = {"--out", "--run-dir", "--mode"}
        self.assertEqual(_strip([x for x in new_sim if x != "--no-cache"], drop), _strip(old_sim, drop))
        self.assertEqual(new_sim[new_sim.index("--mode") + 1], "all")
        self.assertIn("--no-cache", new_sim)
        new_rr = CFG["retrieval_build"]["rerank_argv"]
        self.assertEqual(_strip(new_rr, {"--input", "--out", "--run-dir"}),
                         _strip(old_rr, {"--input", "--out", "--run-dir"}))

    def test_input_hashes(self):
        self.assertIn(CFG["inputs"]["pool"]["sha256"], RUN_SH)
        self.assertIn(CFG["inputs"]["exp014_typed_artifact"]["sha256"], RUN_SH)

    def test_arm_modes_in_run_sh(self):
        for arm, spec in CFG["arms"].items():
            if not isinstance(spec, dict) or "retrieval_mode" not in spec:
                continue
            if spec["retrieval_mode"]:
                self.assertIn(f"{arm}) echo \"--retrieval-mode {spec['retrieval_mode']}\"", RUN_SH)
        for a in CFG["retrieval_build"]["similarity_argv"][1:]:
            if a.startswith("--") and a not in ("--pool-file", "--out", "--run-dir", "--query-glob"):
                self.assertIn(a, RUN_SH)

    def test_every_decode_reads_the_subset(self):
        self.assertIn('arm_input() { case $1 in typed_rerun) echo "$EXP014_SUB" ;; raw|uniform|typed_rebuilt) echo "$ALLMODES_SUB"', RUN_SH)
        start = RUN_SH.index("decomposer() {")
        body = RUN_SH[start: RUN_SH.index("\n}\n", start)]
        self.assertIn("--allow-unpinned-eval-set", body)
        self.assertEqual(RUN_SH.count("--sample-size"), 1)       # the canary only, never a full decode
        self.assertIn("SUBSET=experiments/exp-040/subset_50perhop.json", RUN_SH)
        self.assertIn(f"EXP014_SUB_SHA={CFG['evaluation_subset']['subset_files']['typed_rerun']['sha256']}", RUN_SH)
        self.assertIn('--subset "$SUBSET"', RUN_SH)
        self.assertEqual(CFG["evaluation_subset"]["ids_sha256"], json.loads(MANIFEST.read_text(encoding="utf-8"))["ids_sha256"])

    def test_families_have_declared_sizes(self):
        cc = CFG["comparisons"]
        for fam in cc["holm_families"].values():
            self.assertEqual(len(fam["pairs"]) * len(fam["strata"]) * len(cc["report_card_metrics"]), fam["size"])

    def test_notebook_parses_and_calls_every_step(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        for step in ("retrieval", "typed_rerun", "raw", "uniform", "typed_rebuilt", "compare", "canary"):
            self.assertIn(f'"{step}"', src)
        self.assertIn("launch_sha.txt", src)
        self.assertIn("colab_setup_data.py", src)
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                code = "".join(c["source"])
                code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith(("!", "%")))
                compile(code, "<cell>", "exec")


def _working_bash():
    """A bash that runs (on Windows, `bash` on PATH can be a WSL stub without a distribution)."""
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


@unittest.skipUnless(BASH, "no working bash")
class TestVramGate(unittest.TestCase):
    """run.sh's free-VRAM gate, with a stub nvidia-smi."""

    def _run(self, need: str, smi_out: str) -> subprocess.CompletedProcess:
        start = RUN_SH.index("vram_gate() {")
        fn = RUN_SH[start: RUN_SH.index("\n}\n", start) + 3]
        stub = Path(tempfile.mkdtemp())
        (stub / "nvidia-smi").write_text(f"#!/usr/bin/env bash\necho '{smi_out}'\n", encoding="utf-8", newline="\n")
        (stub / "nvidia-smi").chmod(0o755)
        script = (f'export PATH="$(cd "{stub.as_posix()}" && pwd):$PATH"\n'
                  'log() { echo "$*"; }\n' + fn + f"\nvram_gate {need} decode")
        return subprocess.run([BASH, "-c", script], cwd=REPO, capture_output=True, text=True)

    def test_threshold_matches_config_and_guards_every_launch(self):
        self.assertIn(f"VRAM_DECODE={CFG['gpu']['free_vram_gate_gib']['decode']}", RUN_SH)
        lines = RUN_SH.splitlines()
        for launch in ('decomposer "$arm" --sample-size', 'decomposer "$arm" --resume', 'decomposer "$arm" --output-root'):
            i = next(k for k, l in enumerate(lines) if launch in l)
            self.assertIn("vram_gate", "\n".join(lines[max(0, i - 4): i]), launch)

    def test_refuses_a_busy_gpu(self):
        self.assertEqual(self._run("6", "23034, 1024").returncode, 0)            # L4, ~21.5 GiB free
        busy = self._run("6", "23034, 18432")                                     # ~4.5 GiB free
        self.assertEqual(busy.returncode, 4, busy.stderr)
        self.assertIn("Nothing was started", busy.stderr)


def _row(qid, k=5, ids=None):
    ids = ids or {m: [f"{m}{i}" for i in range(k)] for m in ("raw", "typed", "uniform")}
    return {"query_id": qid, "query_question": "q", **{
        f"{m}_top_k": [{"pool_id": p, "pool_question": "x", "pool_few_shot_decomposition_musique": ["a"]}
                       for p in ids[m]] for m in ("raw", "typed", "uniform")}}


def _ids600():
    """A pinned-600-shaped id list: the real 150 subset ids (MuSiQue prefixes 2hop / 3hop1 / 3hop2 /
    4hop1..3) plus synthetic fillers to 200 per hop, in hop order like the real artifacts."""
    out = []
    for h in ("2", "3", "4"):
        real = [q for q in SUBSET_IDS if q.startswith(h + "hop")]
        fill = [f"{h}hop{'' if h == '2' else '1'}__fill{i}" for i in range(200 - len(real))]
        out += sorted(real + fill)
    return out


class TestCheckRetrieval(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.e14 = self.tmp / "e14.jsonl"
        self.art = self.tmp / "art.jsonl"
        base = [{"query_id": q, "typed_top_k": _row(q)["typed_top_k"]} for q in _ids600()]
        self.e14.write_text("\n".join(json.dumps(r) for r in base) + "\n", encoding="utf-8")
        self.sha14 = CR.sha256(self.e14)

    def _write(self, rows):
        self.art.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_identity_and_pin(self):
        rows = [_row(q) for q in _ids600()]
        rows[0]["typed_top_k"] = list(reversed(rows[0]["typed_top_k"]))
        self._write(rows)
        rep = CR.check(self.art, self.e14, k=5, exp014_sha256=self.sha14, expected_rows=600, expected_per_hop=200)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["typed_identity"]["identical"], 599)
        self.assertEqual(rep["typed_identity"]["identical_as_set_any_order"], 600)
        pin = self.tmp / "PIN"
        self.assertEqual(CR.apply_pin(pin, rep["artifact_sha256"]), "pinned")
        self.assertEqual(CR.apply_pin(pin, rep["artifact_sha256"]), "verified")
        with self.assertRaises(SystemExit):
            CR.apply_pin(pin, "0" * 64)

    def test_real_musique_prefixes_count_per_hop(self):
        # '3hop1__' / '4hop2__' ids: a split on 'hop__' would count them as no hop at all
        self.assertEqual(CR.hop_of("3hop1__694534_160088_49779"), "3")
        self.assertEqual(CR.hop_of("4hop2__1"), "4")
        self.assertEqual(CR.hop_of("2hop__623501_297043"), "2")
        self._write([_row(q) for q in _ids600()])
        rep = CR.check(self.art, self.e14, k=5, exp014_sha256=self.sha14, expected_rows=600, expected_per_hop=200)
        self.assertEqual(rep["per_hop"], {"2": 200, "3": 200, "4": 200})
        self.assertTrue(rep["ok"], rep["errors"])

    def test_subset_identity(self):
        rows = [_row(q) for q in _ids600()]
        sub = set(SUBSET_IDS)
        flipped = [r for r in rows if r["query_id"] in sub][:2] + [r for r in rows if r["query_id"] not in sub][:3]
        for r in flipped:
            r["typed_top_k"] = list(reversed(r["typed_top_k"]))
        self._write(rows)
        rep = CR.check(self.art, self.e14, k=5, exp014_sha256=self.sha14, expected_rows=600, expected_per_hop=200,
                       subset_ids=sub)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["typed_identity"]["identical"], 595)
        self.assertEqual(rep["typed_identity_subset"]["compared"], 150)
        self.assertEqual(rep["typed_identity_subset"]["identical"], 148)
        self.assertEqual(len(rep["typed_identity_subset"]["differing_ids"]), 2)

    def test_refuses_short_lists_and_wrong_ids(self):
        rows = [_row(q) for q in _ids600()]
        rows[5]["raw_top_k"] = rows[5]["raw_top_k"][:3]
        rows[6]["query_id"] = "2hop__other"
        self._write(rows)
        rep = CR.check(self.art, self.e14, k=5, exp014_sha256=self.sha14, expected_rows=600, expected_per_hop=200)
        self.assertFalse(rep["ok"])
        self.assertEqual(len(rep["errors"]), 2)

    def test_refuses_wrong_exp014(self):
        self._write([_row(q) for q in _ids600()])
        rep = CR.check(self.art, self.e14, k=5, exp014_sha256="f" * 64, expected_rows=600, expected_per_hop=200)
        self.assertFalse(rep["ok"])


class TestHealth(unittest.TestCase):
    gate = CFG["output_health_gate"]

    def test_full_is_the_subset_size(self):
        self.assertEqual(self.gate["rows_expected"]["full"], len(SUBSET_IDS))
        self.assertEqual(self.gate["rows_expected"]["canary"], 20)

    def test_thresholds(self):
        ok = [{"decomposition": "1. a", "hit_max_new_tokens": False}] * 150
        self.assertTrue(CH.health(ok, self.gate, "full")["ok"])
        one_empty = [{"decomposition": ""}] + ok[1:]
        self.assertTrue(CH.health(one_empty, self.gate, "full")["ok"])          # floor(0.01 * 150) = 1
        two_empty = [{"decomposition": " "}] * 2 + ok[2:]
        self.assertFalse(CH.health(two_empty, self.gate, "full")["ok"])
        self.assertFalse(CH.health(ok[:149], self.gate, "full")["ok"])
        self.assertFalse(CH.health(ok + ok[:450], self.gate, "full")["ok"])     # the old 600 is refused
        self.assertFalse(CH.health([{"decomposition": ""}] * 20, self.gate, "canary")["ok"])
        self.assertTrue(CH.health(ok[:20], self.gate, "canary")["ok"])
        capped7 = [{"decomposition": "x", "hit_max_new_tokens": True}] * 7 + ok[7:]
        self.assertTrue(CH.health(capped7, self.gate, "full")["ok"])            # floor(0.05 * 150) = 7
        capped8 = [{"decomposition": "x", "hit_max_new_tokens": True}] * 8 + ok[8:]
        self.assertFalse(CH.health(capped8, self.gate, "full")["ok"])


def _per_item(path: Path, seed: int, ids=None):
    rng = random.Random(seed)
    items = []
    for q in (ids if ids is not None else SUBSET_IDS):
        items.append({"item_id": q, "gold_hop_count": int(q[0]), "question": q,
                      "break_exact_match": float(rng.random() < 0.3), "hop_count_exact_match": float(rng.random() < 0.6),
                      "under_decomposition": float(rng.random() < 0.2), "over_decomposition": float(rng.random() < 0.1),
                      "sari": rng.random(), "ged": rng.random(), "chain_validity": rng.random()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"items": items}), encoding="utf-8")


class TestSubset(unittest.TestCase):
    def test_committed_manifest(self):
        m = SUB.load_manifest(MANIFEST)          # refuses if ids and recorded sha256 disagree
        self.assertEqual((m["seed"], m["per_hop"], m["n"]), (42, 50, 150))
        self.assertEqual({h: len(v) for h, v in m["ids_by_hop"].items()}, {"2": 50, "3": 50, "4": 50})
        for h, v in m["ids_by_hop"].items():
            self.assertTrue(all(SUB.hop_of(q) == h for q in v))
            self.assertEqual(v, sorted(v))
        self.assertEqual(m["drawn_from"]["sha256"], CFG["inputs"]["exp014_typed_artifact"]["sha256"])
        self.assertEqual(SUB.ids_sha256(SUBSET_IDS), m["ids_sha256"])

    def test_draw_is_deterministic_and_stratified(self):
        pinned = _ids600()
        a, b = SUB.draw(pinned), SUB.draw(list(reversed(pinned)))
        self.assertEqual(a, b)                   # input order does not matter
        self.assertEqual({h: len(v) for h, v in a.items()}, {"2": 50, "3": 50, "4": 50})
        self.assertTrue(set(q for v in a.values() for q in v) <= set(pinned))
        self.assertNotEqual(SUB.draw(pinned, seed=43), a)
        with self.assertRaises(SystemExit):
            SUB.draw([q for q in pinned if not q.startswith("4")])

    @unittest.skipUnless(EXP014_ART.exists(), "exp-014 artifact not restored under runs/")
    def test_manifest_redraws_from_the_exp014_artifact(self):
        ids = [json.loads(l)["query_id"] for l in EXP014_ART.read_text(encoding="utf-8").splitlines() if l.strip()]
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(SUB.draw(ids), m["ids_by_hop"])
        self.assertEqual(SUB.file_sha256(EXP014_ART), m["drawn_from"]["sha256"])

    def _artifact(self, tmp: Path, ids) -> Path:
        p = tmp / "in.jsonl"
        p.write_bytes(b"".join(json.dumps(_row(q)).encode() + b"\n" for q in ids))
        return p

    def test_filter_keeps_exact_ids_in_input_order_byte_for_byte(self):
        tmp = Path(tempfile.mkdtemp())
        inp = self._artifact(tmp, _ids600())
        out = tmp / "sub" / "out.jsonl"
        rep = SUB.filter_file(MANIFEST, inp, out)
        self.assertEqual((rep["rows"], rep["per_hop"], rep["action"]), (150, {"2": 50, "3": 50, "4": 50}, "written"))
        lines = out.read_bytes().splitlines(keepends=True)
        got = [json.loads(l)["query_id"] for l in lines]
        self.assertEqual(sorted(got), SUBSET_IDS)
        self.assertEqual(got, [q for q in _ids600() if q in set(SUBSET_IDS)])     # input order
        src = {json.loads(l)["query_id"]: l for l in inp.read_bytes().splitlines(keepends=True)}
        self.assertTrue(all(src[q] == l for q, l in zip(got, lines)))            # unchanged bytes
        first = out.read_bytes()
        self.assertEqual(SUB.filter_file(MANIFEST, inp, out)["action"], "verified")
        self.assertEqual(out.read_bytes(), first)
        out.write_bytes(first[:-1])
        with self.assertRaises(SystemExit):                                       # never rewritten
            SUB.filter_file(MANIFEST, inp, out)

    def test_filter_refuses_missing_or_duplicated_ids(self):
        tmp = Path(tempfile.mkdtemp())
        ids = [q for q in _ids600() if q != SUBSET_IDS[3]]
        with self.assertRaises(SystemExit):
            SUB.filter_file(MANIFEST, self._artifact(tmp, ids), tmp / "a.jsonl")
        with self.assertRaises(SystemExit):
            SUB.filter_file(MANIFEST, self._artifact(tmp, _ids600() + [SUBSET_IDS[0]]), tmp / "b.jsonl")

    def test_tampered_manifest_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        m["ids_by_hop"]["2"][0] = "2hop__swapped"
        (tmp / "m.json").write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(SystemExit):
            SUB.load_manifest(tmp / "m.json")


class TestCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C = _load("exp040_compare", EXP / "compare.py")
        cls.C.R.ITER = 200   # speed only; the run uses configs/musique_eval.json's count

    def _tree(self, identical: int, with_rebuilt: bool):
        root = Path(tempfile.mkdtemp())
        run = root / "exp-040"
        for i, arm in enumerate(("typed_rerun", "raw", "uniform") + (("typed_rebuilt",) if with_rebuilt else ())):
            _per_item(run / arm / "eval" / "eval_per_item.json", i)
        _per_item(root / "exp-032" / "exp-020" / "eval" / "eval_per_item.json", 9, ids=_ids600())  # stored: 600
        (run / "retrieval").mkdir(parents=True)
        (run / "retrieval" / "check.json").write_text(json.dumps(
            {"artifact_sha256": "a" * 64, "typed_identity": {"compared": 600, "identical": 600},
             "typed_identity_subset": {"compared": 150, "identical": identical}}), encoding="utf-8")
        (run / "retrieval" / "PINNED_SHA256").write_text("a" * 64, encoding="utf-8")
        res = [{"query_id": q, "decomposition": "a"} for q in SUBSET_IDS]
        d = run / "typed_rerun" / "decomposer" / "20260101_000000"
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
        stored = root / "exp-032" / "exp-020" / "reparse"
        stored.mkdir(parents=True)
        # stored exp-020 covers the 600: one subset row differs, and every non-subset row differs
        # too (those must be ignored by the hardware control)
        sres = [{"query_id": q, "decomposition": "a" if q in set(SUBSET_IDS) else "z"} for q in _ids600()]
        sres[[r["query_id"] for r in sres].index(SUBSET_IDS[0])]["decomposition"] = "b"
        (stored / "results.json").write_text(json.dumps(sres), encoding="utf-8")
        return root

    def test_identical_typed_uses_rerun(self):
        root = self._tree(150, with_rebuilt=False)
        out = root / "cm.json"
        self.C.main(["--runs-root", str(root), "--out", str(out)])
        m = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(m["typed_comparator"]["system"], "typed_rerun")
        self.assertEqual(m["families"]["F1_primary_overall"]["size"], 14)
        self.assertEqual(m["families"]["F2_primary_per_hop"]["size"], 42)
        self.assertEqual(m["hardware_control"]["identical_decompositions"], 149)
        self.assertEqual(m["hardware_control"]["items"], 150)
        self.assertEqual(m["evaluation_subset"]["n"], 150)
        for key in ("typed_rerun", "raw", "uniform", "exp020_stored"):
            self.assertEqual(m["inputs"][key]["n_items"], 150)
        for st, n in (("overall", 150), ("2", 50), ("3", 50), ("4", 50)):
            self.assertEqual(m["pairs"]["typed_vs_raw"]["strata"][st]["n"], n)
        self.assertFalse(m["hardware_control"]["reproduced"])
        self.assertNotIn("typed_rebuilt_vs_typed_rerun", m["pairs"])
        self.assertEqual(m["pairs"]["typed_vs_raw"]["system_a"], "typed_rerun")

    def test_arm_on_the_600_is_refused(self):
        root = self._tree(150, with_rebuilt=False)
        _per_item(root / "exp-040" / "raw" / "eval" / "eval_per_item.json", 1, ids=_ids600())
        with self.assertRaises(SystemExit):
            self.C.main(["--runs-root", str(root), "--out", str(root / "cm.json")])

    def test_check_must_describe_the_pinned_artifact(self):
        root = self._tree(150, with_rebuilt=False)
        (root / "exp-040" / "retrieval" / "PINNED_SHA256").write_text("b" * 64, encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.C.main(["--runs-root", str(root), "--out", str(root / "cm.json")])
        (root / "exp-040" / "retrieval" / "PINNED_SHA256").unlink()
        with self.assertRaises(SystemExit):
            self.C.main(["--runs-root", str(root), "--out", str(root / "cm.json")])

    def test_differing_typed_requires_rebuilt(self):
        root = self._tree(149, with_rebuilt=False)
        with self.assertRaises(SystemExit):
            self.C.main(["--runs-root", str(root), "--out", str(root / "cm.json")])
        root = self._tree(149, with_rebuilt=True)
        self.C.main(["--runs-root", str(root), "--out", str(root / "cm.json")])
        m = json.loads((root / "cm.json").read_text(encoding="utf-8"))
        self.assertEqual(m["typed_comparator"]["system"], "typed_rebuilt")
        self.assertEqual(m["pairs"]["typed_vs_uniform"]["system_a"], "typed_rebuilt")
        self.assertIn("typed_rebuilt_vs_typed_rerun", m["pairs"])


if __name__ == "__main__":
    unittest.main()
