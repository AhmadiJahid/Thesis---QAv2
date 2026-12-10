#!/usr/bin/env python3
"""GPU-free checks for exp-044 (two small decomposers of different families, ADR 0050).

- Only the base model moves: the training command is exp-026's plus --model, the shared training
  config equals exp-026's run snapshot, the prompting command is exp-021's with --model, the
  fine-tune evaluations are exp-026's protocol at 4-bit (primary) and fp16 (secondary), and the
  MetaQA commands are exp-039's.
- The two new model folders are byte-copies of qwen2_5_7b_instruct apart from name/id/notes, and
  every LoRA target module name exists in both architectures.
- run.sh's GPU launches are all gated; gates.py, compare.py and the MetaQA report config behave as
  the plan says, on synthetic files.

Run::

    python -m pytest tests/test_exp044_plan.py -q
"""
from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
EXP = REPO / "experiments" / "exp-044"
CFG = json.loads((EXP / "run_config.json").read_text(encoding="utf-8"))
EXP026 = json.loads((REPO / "experiments" / "exp-026" / "config.json").read_text(encoding="utf-8"))
EXP021 = json.loads((REPO / "experiments" / "exp-021" / "config.json").read_text(encoding="utf-8"))
RUN_SH = (EXP / "run.sh").read_text(encoding="utf-8")
EXP039_RUN_SH = (REPO / "experiments" / "exp-039" / "run.sh").read_text(encoding="utf-8")
NOTEBOOK = REPO / "notebooks" / "exp-044_small_models_colab.ipynb"
MODELS_DIR = REPO / "components" / "decomposer" / "models"
MODELS = ["qwen2_5_1_5b_instruct", "smollm2_1_7b_instruct"]

from run_config import load_config  # noqa: E402
import finetune_data as fd  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("exp044_gates", EXP / "gates.py")


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def _strip(argv, *flags):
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


class TestModelFolders(unittest.TestCase):
    def test_folders_are_copies_of_the_qwen2_5_7b_folder(self):
        base_dir = MODELS_DIR / "qwen2_5_7b_instruct"
        base = load_config(base_dir / "config.json")
        for m in MODELS:
            d = MODELS_DIR / m
            for f in ("prompt.md", "prompt_unguided.md"):
                self.assertEqual((d / f).read_bytes().replace(b"\r\n", b"\n"),
                                 (base_dir / f).read_bytes().replace(b"\r\n", b"\n"), f"{m}/{f}")
            cfg = load_config(d / "config.json")
            self.assertEqual(cfg["model_name"], m)
            self.assertEqual(cfg["model_id"], CFG["models"][m]["model_id"])
            for k in set(base) | set(cfg):
                if k in ("model_name", "model_id", "notes", "_config_path"):
                    continue
                self.assertEqual(cfg.get(k), base.get(k), f"{m}: {k}")
            self.assertIn("ADR 0050", cfg["notes"])
            self.assertIn(CFG["models"][m]["hf_revision"], cfg["notes"])

    def test_param_counts_under_every_ceiling(self):
        limits = load_config("model_limits.json")
        for m in MODELS:
            n = CFG["models"][m]["parameters_safetensors"]
            self.assertLess(n, limits["decomposer_max_params"])
            self.assertLess(n, limits["default_max_params"])
            self.assertFalse(CFG["models"][m]["gated"])

    def test_lora_targets_exist_in_both_architectures(self):
        # Qwen2 and Llama decoder layers both name their projections q/k/v/o_proj and gate/up/down_proj.
        targets = load_config("finetune_decomposer.json")["lora"]["target_modules"]
        self.assertEqual(targets, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    def test_expected_trainable_counts_follow_from_the_configs(self):
        r = load_config("finetune_decomposer.json")["lora"]["r"]

        def count(h, kv, i, layers):
            return layers * r * ((h + h) + 2 * (h + kv) + (h + h) + 3 * (h + i))
        self.assertEqual(count(1536, 256, 8960, 28), CFG["models"]["qwen2_5_1_5b_instruct"]["lora_trainable_parameters_expected"])
        self.assertEqual(count(2048, 2048, 8192, 24), CFG["models"]["smollm2_1_7b_instruct"]["lora_trainable_parameters_expected"])


class TestOnlyTheModelMoves(unittest.TestCase):
    def test_training_blocks_equal_exp026_snapshot(self):
        cfg = load_config("finetune_decomposer.json")
        snap = EXP026["training_run_config"]
        for block in ("lora", "training", "loader"):
            self.assertEqual(cfg[block], snap[block], block)
        self.assertEqual(fd.resolve_arm(cfg, "pool_2000_imbalanced"), snap["arm_spec"])

    def test_train_argv_is_exp026s_plus_model(self):
        t = CFG["train"]
        for m in MODELS:
            argv = [a.replace("{model}", m) for a in t["argv_template"]]
            self.assertEqual(_flag(argv, "--model"), m)
            self.assertEqual(_flag(argv, "--output-root"), f"runs/exp-044/{m}/train")
            self.assertEqual(_strip(argv, "--model", "--output-root"), _strip(t["exp026_argv"], "--output-root"))
        self.assertEqual(_flag(t["exp026_argv"], "--quantization"), EXP026["training_run_config"]["quantization"])
        self.assertEqual(int(_flag(t["exp026_argv"], "--seed")), EXP026["training_run_config"]["seed"])
        self.assertEqual(t["gate"]["seed"], EXP026["training_run_config"]["seed"])

    def test_prompted_argv_is_exp021s_with_the_model(self):
        p = CFG["musique"]["prompted"]
        self.assertEqual(_strip(p["argv_template"], "--model"), _strip(p["exp021_argv"], "--model", "--output-root"))
        self.assertEqual(_flag(p["exp021_argv"], "--model"), EXP021["model"])
        self.assertEqual(_flag(p["exp021_argv"], "--quantization"), EXP021["quantization"])
        self.assertEqual(_flag(p["exp021_argv"], "--condition"), EXP021["condition"])
        self.assertEqual(EXP021["retrieval"]["input_sha256"], CFG["inputs"]["retrieval"]["sha256"])
        self.assertFalse(EXP021["no_few_shot"])

    def test_ft_eval_argv_is_exp026s_protocol(self):
        dec = EXP026["decomposer_run_config"]
        for arm, prec in (("ft_4bit", "4bit"), ("ft_fp16", "none")):
            argv = CFG["musique"][arm]["argv_template"]
            self.assertEqual(_flag(argv, "--quantization"), prec)
            self.assertEqual(_flag(argv, "--condition"), dec["condition"])
            self.assertEqual(int(_flag(argv, "--seed")), dec["seed"])
            self.assertIn("--no-few-shot", argv)
            self.assertEqual(dec["retrieval"]["input_sha256"], CFG["inputs"]["retrieval"]["sha256"])
        self.assertEqual(dec["quantization"], "none")   # the fp16 eval is exp-026's exact precision
        self.assertEqual(_strip(CFG["musique"]["ft_4bit"]["argv_template"], "--quantization"),
                         _strip(CFG["musique"]["ft_fp16"]["argv_template"], "--quantization"))

    def test_metaqa_argv_is_exp039s(self):
        mq = CFG["metaqa"]
        self.assertIn("--config decomposer_metaqa_eval250.json", EXP039_RUN_SH)
        self.assertIn("--seed 42 --quantization 4bit", EXP039_RUN_SH)
        n = len(mq["prompted_argv_template"])
        self.assertEqual(mq["ft_argv_template"][:n], mq["prompted_argv_template"])
        self.assertEqual(mq["ft_argv_template"][n:], ["--adapter", "{adapter}", "--no-few-shot"])
        self.assertEqual(_flag(mq["prompted_argv_template"], "--quantization"), "4bit")
        self.assertIn("--no-few-shot", mq["ft_argv_template"])
        for c in (mq["compile_execute_strict_config"], mq["compile_execute_lenient_config"]):
            self.assertIn(c, EXP039_RUN_SH)
            self.assertIn(c, RUN_SH)

    def test_run_sh_uses_these_commands(self):
        flat = re.sub(r"\s+", " ", RUN_SH.replace("\\\n", " "))
        self.assertIn('train_lora.py --arm pool_2000_imbalanced --model "$m" --quantization 4bit --seed 42', flat)
        self.assertIn("--config decomposer_musique.json --condition unguided --seed 42", flat)
        self.assertIn("--config decomposer_metaqa_eval250.json --seed 42", flat)
        self.assertIn("ft_eval \"${2:-}\" 4bit ft_4bit", RUN_SH)
        self.assertIn("ft_eval \"${2:-}\" none ft_fp16", RUN_SH)
        self.assertIn('--adapter "$adapter" --no-few-shot', RUN_SH)
        self.assertIn("--config metaqa_arm_report_exp044.json", RUN_SH)
        self.assertIn(CFG["inputs"]["pool"]["sha256"], RUN_SH)
        self.assertIn(CFG["inputs"]["retrieval"]["sha256"], RUN_SH)
        self.assertIn(CFG["inputs"]["metaqa_kb_sha256"], RUN_SH)
        self.assertIn('MODELS="' + " ".join(MODELS) + '"', RUN_SH)
        self.assertEqual(CFG["model_order"], MODELS)

    def test_notebook(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"])
        for step in ("canary", "prompted", "train", "ft4", "metaqa_eval_set", "metaqa_prompted", "metaqa_ft",
                     "ft16", "metaqa_report", "compare"):
            self.assertIn(f'"{step}"', src)
        for needle in ("launch_sha.txt", "colab_setup_data.py", "EXP044_COMMIT", "EXP044_BRANCH",
                       "thesis-exp-044", 'if not os.path.isdir("/content/drive/MyDrive")',
                       'if not os.environ.get("HF_TOKEN")', "hf_revision", "rc == 4"):
            self.assertIn(needle, src)
        self.assertNotIn("break_rescore", src.split("Copy back")[0].replace("Break re-score is left", ""))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "<cell>", "exec")


class TestConfigs(unittest.TestCase):
    def test_metaqa_report_config_is_exp039s_but_the_arms(self):
        base = load_config("metaqa_arm_report.json")
        new = load_config("metaqa_arm_report_exp044.json")
        for k in set(base) | set(new):
            if k in ("_note", "comparisons", "run_subdir", "_config_path"):
                continue
            self.assertEqual(new.get(k), base.get(k), k)
        self.assertEqual(new["comparisons"], [[f"{m}_ft", f"{m}_prompted"] for m in MODELS])
        self.assertEqual(sorted(sum(new["comparisons"], [])), sorted(CFG["metaqa"]["arms"]))

    def test_break_configs_are_exp035s_settings_and_descriptive(self):
        base = load_config("break_hg_rescore_exp035.json")
        for name, arms in (("break_hg_rescore_exp044.json", ("prompted", "ft_4bit")),
                           ("break_hg_rescore_exp044_fp16.json", ("ft_fp16",))):
            c = load_config(name)
            for k in ("seed", "spacy_model", "ged_budget_seconds", "workers"):
                self.assertEqual(c[k], base[k], k)
            self.assertEqual(c["paired_family"]["pairs"], [])
            want = {f"exp-044/{m}/{a}/eval/eval_per_item.json" for m in MODELS for a in arms}
            self.assertEqual(set(c["arms"].values()), want)
            for rel in c["arms"].values():
                self.assertIn("runs/" + rel, json.dumps(CFG["compare"]["systems"]))

    def test_compare_families_shape(self):
        cc = CFG["compare"]
        self.assertEqual(len(cc["report_card_metrics"]), 7)
        for name, p in cc["primary_pairs"].items():
            self.assertTrue(p["system_a"].endswith("_ft_4bit") and p["system_b"].endswith("_prompted"))
            self.assertEqual(sorted(len(s) for s in p["families"].values()), [1, 3])
        self.assertEqual(set(cc["required_systems"]),
                         {f"{m}_{a}" for m in MODELS for a in ("prompted", "ft_4bit")})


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


def _bash_fn(name: str) -> str:
    start = RUN_SH.index(f"{name}() {{")
    return RUN_SH[start: RUN_SH.index("\n}\n", start) + 3]


@unittest.skipUnless(BASH, "no working bash")
class TestLaunchGates(unittest.TestCase):
    def _run(self, script: str, cwd: Path, smi_out: str | None = None) -> subprocess.CompletedProcess:
        if smi_out is not None:
            stub = Path(tempfile.mkdtemp())
            (stub / "nvidia-smi").write_text(f"#!/usr/bin/env bash\necho '{smi_out}'\n", encoding="utf-8", newline="\n")
            (stub / "nvidia-smi").chmod(0o755)
            script = f'export PATH="$(cd "{stub.as_posix()}" && pwd):$PATH"\n' + script
        return subprocess.run([BASH, "-c", script], cwd=cwd, capture_output=True, text=True)

    def test_thresholds_match_run_config(self):
        g = CFG["gpu"]["free_vram_gate_gib"]
        self.assertIn(f"VRAM_TRAIN={g['train']}\n", RUN_SH)
        self.assertIn(f"VRAM_FP16={g['decode_fp16']}\n", RUN_SH)
        self.assertIn(f"VRAM_4BIT={g['decode_4bit']}\n", RUN_SH)
        lines = RUN_SH.splitlines()
        launches = [i for i, l in enumerate(lines)
                    if "train_lora.py --arm" in l or re.search(r"\$PY \$\(?(cmd|dec_musique)", l.replace('"', ""))]
        self.assertGreaterEqual(len(launches), 4)
        for i in launches:
            ctx = "\n".join(lines[max(0, i - 3): i + 1])
            self.assertIn("launch_clean", ctx, lines[i])
            self.assertIn("vram_gate", ctx, lines[i])

    def test_vram_gate_and_precision_mapping(self):
        fns = 'log() { echo "$*"; }\nVRAM_FP16=6\nVRAM_4BIT=4\n' + _bash_fn("vram_gate") + _bash_fn("vram_for")
        # an L4 with exp-041's fp16 eval resident (~14.1 GiB of 22.5): ~8.4 GiB free
        busy41 = "23034, 14438"
        for need in (CFG["gpu"]["free_vram_gate_gib"][k] for k in ("train", "decode_fp16", "decode_4bit")):
            r = self._run(fns + f"\nvram_gate {need} step", REPO, busy41)
            self.assertEqual(r.returncode, 0, r.stderr)
        full = self._run(fns + "\nvram_gate 4 step", REPO, "23034, 21000")
        self.assertEqual(full.returncode, 4)
        self.assertIn("Nothing was started", full.stderr)
        self.assertEqual(self._run(fns + "\nvram_for none", REPO).stdout.strip(), "6")
        self.assertEqual(self._run(fns + "\nvram_for 4bit", REPO).stdout.strip(), "4")

    def test_check_model(self):
        fns = 'MODELS="' + " ".join(MODELS) + '"\n' + _bash_fn("check_model")
        self.assertEqual(self._run(fns + "\ncheck_model smollm2_1_7b_instruct", REPO).returncode, 0)
        self.assertEqual(self._run(fns + "\ncheck_model mistral_7b_instruct", REPO).returncode, 2)
        self.assertEqual(self._run(fns + "\ncheck_model", REPO).returncode, 2)

    def test_launch_clean_counts_untracked_files(self):
        repo = Path(tempfile.mkdtemp())
        for cmd in (["git", "init", "-q"], ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q",
                                             "--allow-empty", "-m", "x"]):
            subprocess.run(cmd, cwd=repo, check=True)
        fn = _bash_fn("launch_clean")
        self.assertEqual(self._run(fn + "\nlaunch_clean", repo).returncode, 0)
        (repo / "stray.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self._run(fn + "\nlaunch_clean", repo).returncode, 2)

    def test_bash_syntax(self):
        r = subprocess.run([BASH, "-n", str(EXP / "run.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


def _train_metrics(model="qwen2_5_1_5b_instruct", commit="c" * 40):
    g = CFG["train"]["gate"]
    return {"training_source_sha256": g["training_source_sha256"],
            "dataset": {"num_examples": 2000, "hop_counts": {"2": 1461, "3": 413, "4": 126}},
            "eval_overlap": {"overlap_count": 0}, "quantization": "4bit", "model_id": CFG["models"][model]["model_id"],
            "train_result": {"global_step": 250}, "seed": 42,
            "base_model_size": {"ceiling_asserted": True}, "lora_model_size": {"ceiling_asserted": True},
            "git": {"commit": commit, "dirty": False}, "dry_run": False}


class TestGates(unittest.TestCase):
    def test_train_gate(self):
        g = CFG["train"]["gate"]
        qid = CFG["models"]["qwen2_5_1_5b_instruct"]["model_id"]
        sid = CFG["models"]["smollm2_1_7b_instruct"]["model_id"]
        self.assertTrue(all(G.train_checks(_train_metrics(), g, model_id=qid, commit="c" * 40).values()))
        self.assertFalse(G.train_checks(_train_metrics(), g, model_id=sid, commit="c" * 40)["model_id"])
        m = _train_metrics(); m["train_result"]["global_step"] = 120
        self.assertFalse(G.train_checks(m, g, model_id=qid, commit="c" * 40)["global_step"])
        m = _train_metrics(); m["seed"] = 43
        self.assertFalse(G.train_checks(m, g, model_id=qid, commit="c" * 40)["seed"])

    def _decode(self, n, empty=0, role="adapter", task="musique", prec="4bit", degenerate=0, at_cap=0):
        rows = [{"decomposition": "" if i < empty else "x?", "decomposition_raw": "!!!!!!!!!!" if i >= n - degenerate else "x?",
                 "hit_max_new_tokens": i < at_cap} for i in range(n)]
        hops = ("2", "3", "4") if task == "musique" else ("1", "2", "3")
        dm = {"rows_loaded_total": n, "rows_loaded_per_hop": {h: n // 3 for h in hops}, "dry_run": False,
              "model_size": {"ceiling_asserted": True}, "anchor_prompts_logged": 45,
              "no_few_shot": role == "adapter", "adapter_prompt_parity": {"checked": True, "mismatches": []}}
        dc = {"retrieval": {"input_sha256": CFG["eval_gate"]["retrieval_input_sha256"]},
              "git": {"commit": "c", "dirty": False}, "quantization": prec,
              "model_id": CFG["models"]["qwen2_5_1_5b_instruct"]["model_id"]}
        return dm, dc, rows

    def _check(self, *a, **k):
        task, kind, role, prec = k.pop("task"), k.pop("kind"), k.pop("role"), k.pop("prec")
        return G.decode_checks(*a, CFG, task=task, kind=kind, role=role, precision=prec,
                               model_id=CFG["models"]["qwen2_5_1_5b_instruct"]["model_id"], commit="c")

    def test_decode_gate_musique(self):
        ok, h = self._check(*self._decode(600, 150, at_cap=300), task="musique", kind="full", role="adapter", prec="4bit")
        self.assertTrue(all(ok.values()), ok)   # 25% empty and 50% at the token cap: recorded, not blocking
        self.assertEqual(h["at_max_new_tokens_reported_only"], 300)
        bad, _ = self._check(*self._decode(600, 151), task="musique", kind="full", role="adapter", prec="4bit")
        self.assertFalse(bad["empty_within_threshold"])
        bad, _ = self._check(*self._decode(600, 0, degenerate=7), task="musique", kind="full", role="adapter", prec="4bit")
        self.assertFalse(bad["degenerate_within_threshold"])
        bad, _ = self._check(*self._decode(600, 0, prec="none"), task="musique", kind="full", role="adapter", prec="4bit")
        self.assertFalse(bad["precision"])
        c, _ = self._check(*self._decode(20, 0, "prompted"), task="musique", kind="canary", role="prompted", prec="4bit")
        self.assertTrue(all(c.values()), c)
        c, _ = self._check(*self._decode(20, 20, "prompted"), task="musique", kind="canary", role="prompted", prec="4bit")
        self.assertFalse(c["not_all_empty"])

    def test_decode_gate_metaqa(self):
        dm, dc, rows = self._decode(750, 0, "adapter", task="metaqa")
        dc.pop("retrieval")
        ok, _ = self._check(dm, dc, rows, task="metaqa", kind="full", role="adapter", prec="4bit")
        self.assertTrue(all(ok.values()), ok)
        self.assertNotIn("anchors", ok)
        self.assertNotIn("retrieval_sha256", ok)


def _ids():
    return [f"{h}hop__{i}" for h in (2, 3, 4) for i in range(200)]


def _per_item(path, seed, shift=0.0):
    rng = random.Random(seed)
    items = [{"item_id": q, "gold_hop_count": int(q[0]),
              "break_exact_match": float(rng.random() < 0.3 + shift), "hop_count_exact_match": float(rng.random() < 0.5 + shift),
              "under_decomposition": float(rng.random() < 0.3 - shift), "over_decomposition": float(rng.random() < 0.1),
              "sari": rng.random() + shift, "ged": rng.random() - shift, "chain_validity": rng.random() + shift}
             for q in _ids()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"items": items}), encoding="utf-8")


class TestCompare(unittest.TestCase):
    def test_end_to_end_on_synthetic_files(self):
        C = _load("exp044_compare", EXP / "compare.py")
        C.R.ITER = 200   # speed only
        root = Path(tempfile.mkdtemp())
        cc = CFG["compare"]
        # the required systems + one descriptive comparator (exp-021); the fp16 arms are missing
        for i, key in enumerate(cc["required_systems"] + ["exp021_qwen2_5_7b_prompted_4bit"]):
            rel = {**cc["systems"], **cc["descriptive"]["systems"]}[key]
            _per_item(root / Path(rel).relative_to("runs"), i, 0.25 if "_ft_" in key else 0.0)
        out = root / "cm.json"
        C.main(["--runs-root", str(root), "--out", str(out)])
        m = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(sorted(m["families"]), sorted(["F1_qwen2_5_1_5b_overall", "F2_qwen2_5_1_5b_per_hop",
                                                       "F1_smollm2_1_7b_overall", "F2_smollm2_1_7b_per_hop"]))
        self.assertEqual(sorted(f["size"] for f in m["families"].values()), [7, 7, 21, 21])
        # the built-in effect is found
        self.assertGreater(m["families"]["F1_qwen2_5_1_5b_overall"]["holm_significant"], 0)
        self.assertIn("qwen2_5_1_5b_prompted_vs_exp021_qwen2_5_7b", m["pairs"])
        self.assertIn("qwen2_5_1_5b_instruct_ft_fp16_vs_prompted", m["skipped_context_pairs"])
        self.assertIn("exp022_qwen2_5_14b_prompted_4bit", m["missing_optional_inputs"])
        self.assertIn("exp021_qwen2_5_7b_prompted_4bit", m["placement_means"])

    def test_a_missing_required_file_refuses(self):
        C = _load("exp044_compare2", EXP / "compare.py")
        with self.assertRaises(SystemExit):
            C.main(["--runs-root", str(Path(tempfile.mkdtemp())), "--out", str(Path(tempfile.mkdtemp()) / "x.json")])


if __name__ == "__main__":
    unittest.main()
