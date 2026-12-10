# exp-044: two small decomposers of different families on the same tasks

**Status: COMPLETE** (Colab L4, 2026-12-09, commit 01b03a3, final rc 0 for every step over two launches;
see `notes.md`). Results: `compare_metrics.json` (MuSiQue), `metaqa_metrics.json` (MetaQA), Break re-score in
`notes.md`; run note: `notes.md`; log row in `experiments/log.md`. Decisions: ADR 0050.

**Owner's ask (Jahid, 2026-12-09):** "Train/fine-tune really small models, maybe two, as a check:
two other small fine-tuned models on the same tasks. Let's get more results to present."

**Question:** do the fine-tune-vs-prompting readings measured on 7-9B models (exp-026 vs exp-015
on Mistral, exp-036 vs exp-027 on Qwen3.5-9B) appear in ~1.5B models too, and where do small
models sit on the report card next to the 7-14B arms? No direction is asserted. The paired tests
decide.

## The two models

| folder | hub id @ revision | family / arch | params | why |
|---|---|---|---|---|
| `qwen2_5_1_5b_instruct` | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa798` | Qwen2.5 / Qwen2ForCausalLM | 1,543,714,304 | extends the Qwen2.5 size line (7B exp-021, 14B exp-022) downwards with family, prompt and template held |
| `smollm2_1_7b_instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` @ `31b70e2e` | SmolLM2 / LlamaForCausalLM | 1,711,376,384 | a second family at a similar size; **ungated** (see below); Llama names, so exp-026's LoRA target modules apply unchanged |

Both are Apache-2.0 and ungated (HF API, 2026-12-09). Llama-3.2-1B/3B-Instruct and gemma-2-2b-it
were not chosen: they are gated, and the Colab HF token's licence acceptances cannot be checked
from the laptop. Phi-3.5-mini-instruct was not chosen either. It is 3.8B, and its fused
`qkv_proj` / `gate_up_proj` would have forced a change to `lora.target_modules`.

## What is held, what moves

Held: every hyperparameter, read from the **unedited** shared configs.
- Training: pool `pool_2000_imbalanced` (sha256 `cc364662…6646`), 4-bit NF4 QLoRA, r=16 / alpha 32
  / dropout 0.05 on q/k/v/o/gate/up/down_proj, 2 epochs = 250 steps, lr 2e-4 cosine,
  completion-only loss, max_length 1024, bf16, seed 42.
- Decoding: greedy, max_new_tokens 1024, unguided, the ADR 0007 pinned 600 via exp-014's artifact
  (sha256 `3f95c7dc…fdb0`).
- MetaQA: exp-039's eval set (250/hop) and its compile-execute (strict = primary).
- `tests/test_exp044_plan.py` asserts these against exp-026's and exp-021's own run snapshots.

Moves: `--model`. Each new model folder is a byte-copy of `qwen2_5_7b_instruct` (prompt files,
chat-template split, generation, few-shot k, post-processing). Only `model_name`, `model_id` and
`notes` differ. Consequences that come with the model are listed in `run_config.json` →
`one_change`:
- trainable LoRA counts: expected 18.46M / 18.09M, against exp-026's 41.9M (derived, not measured);
- Qwen2.5's hub `repetition_penalty 1.1`, as in exp-021/022;
- SmolLM2's 8k context. The longest logged few-shot prompt is 708 tokens, plus 1024 new tokens.

No hyperparameter needed changing (ADR 0050 item 3).

## Arms per model (all seed 42)

| arm | command | role |
|---|---|---|
| `prompted` | exp-021's command with `--model` (unguided, 4-bit, few-shot from the size2000_imbalanced pool) | comparator |
| `train` | exp-026's `train_lora.py` command with `--model` | the adapter |
| `ft_4bit` | adapter, `--no-few-shot`, `--quantization 4bit` | **PRIMARY** (precision-matched to `prompted`, exp-036's choice) |
| `ft_fp16` | adapter, `--no-few-shot`, `--quantization none` | secondary: exp-026's exact protocol |
| `metaqa_prompted` | exp-039's MetaQA command (4-bit, few-shot from the MetaQA pool) + compile-execute strict/lenient | MetaQA comparator |
| `metaqa_ft` | the same model's exp-044 adapter, 4-bit, `--no-few-shot` + compile-execute | MetaQA fine-tune |

20-question canaries run before each model's first decode and before each full adapter evaluation.

## Pre-declared comparisons (fixed in `run_config.json` before any number; ADR 0036)

- **MuSiQue, per model:** `ft_4bit` vs `prompted`, the 7 report-card terms.
  - F1_<model>_overall: 7 tests.
  - F2_<model>_per_hop: 21 tests.
  - Holm runs within each family: exp-036's F1/F2 shape.
  - p basis: exact McNemar for binary terms, paired t for SARI / GED / chain validity.
- **MetaQA:** ft vs prompted for each model, per hop, exact McNemar on strict EM, one Holm family
  of 6 (exp-039's shape, `configs/metaqa_arm_report_exp044.json`). The report script's secondary
  families come with it.
- **Context (uncorrected, confound named):**
  - fp16 vs prompted;
  - fp16 vs 4-bit of the same adapter;
  - Qwen2.5-1.5B vs Qwen2.5-7B prompting (exp-021): size only;
  - SmolLM2 vs Qwen2.5-1.5B, prompted and fine-tuned: family and size move together.
- **Descriptive:** report-card means overall and per hop beside exp-015/020/021/022/027/026 and
  exp-036. Missing files are listed, never fatal.

## Gates

- Training: exp-026's run with only `model_id` changed. Pool hash, 2,000 rows 1461/413/126,
  overlap 0, 250 steps, seed 42, launch commit, clean tree, ceiling asserted.
- Decode:
  - row counts: 600 = 200/hop, 750 = 250/hop on MetaQA, 20 on a canary;
  - commit, model_id, precision, ceiling, retrieval hash;
  - 45 anchors on MuSiQue;
  - `--no-few-shot` and adapter prompt parity on adapter runs.
- Output health (stated as arbitrary): only a **numerically broken** run blocks. That means more
  than 25% empty rows, or more than 1% rows with a run of `!`. Rows at max_new_tokens are counted
  and never block, because small-model failures are part of what is measured.

## GPU, VRAM and time: ESTIMATES, not measurements

Free-VRAM gate per step:
- training: 7 GiB (estimated peak 3.5-5);
- fp16 decode: 6 GiB (estimate 3.5-4.5);
- 4-bit decode: 4 GiB (estimate 1.5-2.5).

With exp-041's fp16 eval resident on an L4 (~14.1 GiB), ~8 GiB stay free, enough for every step
here. A step that finds the GPU too full starts nothing (exit 4), and the notebook retries every
2 min, for up to 8 h.

L4 time, this notebook alone:
- setup: 15-30 min;
- per model: 1.0-3.4 h (prompted 12-40 min, train 8-25, ft 4-bit 10-35, MetaQA 2 x 10-40,
  fp16 6-25);
- **total: ~2.3-7.5 h**;
- sharing the GPU with exp-041 can stretch each step up to ~2x.

Small models are overhead-bound in decoding, so these times do not fall with parameter count.
Runaway rows at 1024 tokens cost ~25-40 s each. Basis: `run_config.json` → `wall_clock_estimate`.

## How to run (lead)

Headless on Colab, Drive mounted, `HF_TOKEN` set (optional: both models are ungated):

```
EXP044_COMMIT=<sha> EXP044_BRANCH=feature/44-small-models \
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebooks/exp-044_small_models_colab.ipynb
```

Outputs: `MyDrive/thesis-exp-044/`. The first launch pins the commit in `launch_sha.txt`.

## After the run (laptop / contabo, CPU)

1. Copy `MyDrive/thesis-exp-044/runs/exp-044/` to `runs/exp-044/`, `compare_metrics.json` to
   `experiments/exp-044/`, and `runs/exp-044/metaqa_report/arm_report_metrics.json` to
   `experiments/exp-044/metaqa_metrics.json`. Then copy each training and decomposer
   `config.json` / `metrics.json` into `experiments/exp-044/<model>/`.
2. **Break re-score (lead, contabo, exp-035's venv; not in the notebook, which has no spaCy):**
   `PY=<venv>/bin/python bash experiments/exp-044/run.sh break_rescore`. This scores
   `configs/break_hg_rescore_exp044.json` (4 required arms), plus `_fp16.json` if both fp16 files
   exist. It is descriptive, as exp-042.
3. Complete the log row from the metrics files (no hand-typed numbers) and write `notes.md`.

## Framing that binds every claim

- ft vs prompted per model is the fine-tuning gain **on that model**. It holds base model and
  precision, and moves adapter + zero-shot prompt vs no adapter + retrieved exemplars, like
  exp-036's pair (b).
- Small vs large is descriptive. The one clean size contrast is Qwen2.5-1.5B vs 7B prompting
  (context, uncorrected). There is no Qwen2.5-7B fine-tune to pair with.
- SmolLM2 vs Qwen2.5-1.5B moves family, size and training data together. It is never called a
  family effect.
- Non-significance is "not distinguishable", never "equal" (ADR 0036).
