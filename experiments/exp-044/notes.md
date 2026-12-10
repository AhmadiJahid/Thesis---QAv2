# exp-044 — two small decomposers of different families: run note

ADR 0050; plan in `run_config.json` (committed before the run), design in `README.md`. Run on Colab
(NVIDIA L4, 23,034 MiB, driver 580.82.07, compute capability 8.9) on 2026-12-09 from commit
`01b03a348827a2ee195753bd16c5810f9dc79bbd` (PR #80 head; Drive `MyDrive/thesis-exp-044/launch_sha.txt`; every row of
`colab_steps.jsonl` and every training, decomposer and MetaQA report snapshot records it with `git.dirty: false`).

**Committed here:**
- `compare_metrics.json`, copied unchanged from Drive `MyDrive/thesis-exp-044/compare_metrics.json` (449,941 bytes,
  sha256 `93a368e8…d165a`), written on Colab by `compare.py` (`run.sh compare`, rc=0). It records
  `git_head_at_compute` 01b03a3, `run_config_sha256` `d86efba9…ed262a` and `evaluator_sha256` `b3901a32…e6c9e`;
  both equal the sha256 of the files at 01b03a3 (checked locally with `git show 01b03a3:<path> | sha256sum`). Its 14
  per-item inputs are listed with sha256; the six exp-044 ones equal the sha256 of the `eval_per_item.json` files
  downloaded from Drive (checked locally). `compare.py` was not re-run locally.
- `metaqa_metrics.json`, copied unchanged from Drive `runs/exp-044/metaqa_report/arm_report_metrics.json` (the README's
  "after the run" step 1).
- `run_configs/`: per model, the training `config.json` / `metrics.json` (`runs/exp-044/<model>/train/<ts>/`) and the
  decomposer `config.json` / `metrics.json` of each full decode (`<model>/{prompted,ft_4bit,ft_fp16,metaqa_prompted,metaqa_ft}/decomposer/<ts>/`),
  named `<model>_<arm>_{train,decomposer}_{config,metrics}.json`.

**Not copied:** the two adapters (`<model>/train/<ts>/adapter/`, not downloaded, not hashed), the MuSiQue
`results.json` files, the compile-execute per-item outputs and the per-prompt logs. They stay on Drive under
`MyDrive/thesis-exp-044/runs/exp-044/`. The laptop's ignored `runs/exp-044/` holds `compare_metrics.json`,
`colab_steps.jsonl`, `eval_set_manifest.json`, the six `eval_metrics.json` and `eval_per_item.json`, the four MetaQA
`results.json`, every train/decode/canary gate JSON, the decomposer and training snapshots, `metaqa_report/arm_report_metrics.json`,
`driver.log`, `session.md` and the executed notebook (from `MyDrive/thesis-colab-runs/`).

## Completion (Drive `runs/exp-044/colab_steps.jsonl`, 139 rows)

Final rc of every step is 0. Steps with work done (rows with 0 s are attempt 2's skips of completed steps):

| step | rc | wall s | sampled peak MiB (whole GPU) | finished (UTC) | run dir |
|---|---|---|---|---|---|
| canary_qwen2_5_1_5b_instruct | 0 | 60 | 7,170 | 03:26:57 | `canary_prompted` |
| prompted_qwen2_5_1_5b_instruct | 0 | 1,120 | 7,214 | 03:45:38 | `prompted/decomposer/20261209_032659` |
| train_qwen2_5_1_5b_instruct | 0 | 2,659 | 19,222 | 04:29:56 | `train/20261209_034538` |
| ft4_qwen2_5_1_5b_instruct | 0 | 2,322 | 15,974 | 05:08:38 | `ft_4bit/decomposer/20261209_043103` |
| canary_smollm2_1_7b_instruct | 0 | 68 | 7,080 | 05:09:46 | `canary_prompted` |
| prompted_smollm2_1_7b_instruct | 0 | 3,505 | 15,966 | 06:08:11 | `prompted/decomposer/20261209_050948` |
| train_smollm2_1_7b_instruct | 0 | 2,287 | 16,500 | 06:46:18 | `train/20261209_060811` |
| ft4_smollm2_1_7b_instruct | 0 | 1,883 | 15,950 | 07:17:41 | `ft_4bit/decomposer/20261209_064718` |
| metaqa_eval_set | 0 | 3 | 0 | 07:17:44 | `eval_set_manifest.json` |
| metaqa_prompted_qwen2_5_1_5b_instruct (attempt 1) | **1** | 1,192 | 16,624 | 07:37:37 | `metaqa_prompted/decomposer/20261209_071746` |
| metaqa_eval_set (attempt 2) | 0 | 2 | 14,902 | 07:46:08 | — |
| metaqa_prompted_qwen2_5_1_5b_instruct (attempt 2) | 0 | 7 | 14,902 | 07:46:15 | decode kept, compile-execute only |
| metaqa_ft_qwen2_5_1_5b_instruct | 0 | 1,625 | 19,478 | 08:13:20 | `metaqa_ft/decomposer/20261209_074617` |
| metaqa_prompted_smollm2_1_7b_instruct | 0 | 1,245 | 19,520 | 08:34:05 | `metaqa_prompted/decomposer/20261209_081322` |
| metaqa_ft_smollm2_1_7b_instruct | 0 | 1,400 | 19,362 | 08:57:25 | `metaqa_ft/decomposer/20261209_083407` |
| ft16_qwen2_5_1_5b_instruct | **4** ×112 | 0 | 17,930 | 08:57:25 → 12:43:41 | refused, nothing started |
| ft16_qwen2_5_1_5b_instruct | 0 | 1,419 | 20,060 | 13:09:20 | `ft_fp16/decomposer/20261209_124625` |
| ft16_smollm2_1_7b_instruct | 0 | 1,093 | 20,326 | 13:27:33 | `ft_fp16/decomposer/20261209_131003` |
| metaqa_report | 0 | 5 | 16,663 | 13:27:38 | `metaqa_report/` |
| compare | 0 | 5 | 16,663 | 13:27:43 | `compare_metrics.json` |

Step wall time over all 139 rows sums to 21,900 s (6.08 h), inside the 2.3-7.5 h L4 estimate in `run_config.json`
(the estimate was for this notebook alone). The ~3.8 h of free-VRAM waiting is not in that sum.

**Two attempts** (Drive `thesis-colab-runs/exp-044/driver.log`, `thesis-colab-runs/session.md`):
1. Launched 03:23:03 UTC on a headless copy of the notebook (`/content/patched/exp-044.ipynb`), sharing the L4 with
   exp-041. It failed at `metaqa_prompted_qwen2_5_1_5b_instruct` **after** that arm's decode had passed its gate:
   compile-execute imports matplotlib, and matplotlib rejected
   `MPLBACKEND=module://matplotlib_inline.backend_inline`, which ipykernel sets
   (`ValueError: Key backend: 'module://matplotlib_inline.backend_inline' is not a valid value for backend`).
2. Relaunched 07:43:41 UTC with one cell added: `os.environ['MPLBACKEND'] = 'Agg'`. Completed steps were skipped
   (rc 0, 0 s rows), the completed and gated decode `metaqa_prompted/decomposer/20261209_071746` was kept and only its
   compile-execute ran, and every later step ran to the end.

**Notebook patch.** The executed notebook (attempt 2, `thesis-colab-runs/exp-044/executed.ipynb`) has 19 cells. Its
18 other cell sources are identical to `notebooks/exp-044_small_models_colab.ipynb` at 01b03a3 (checked locally); the
one extra cell, at index 1, is the `MPLBACKEND = 'Agg'` line. It sets a plotting backend only and changes no
experiment setting. No cell errored. The Drive-mount and HF-token cells skip themselves when Drive is mounted and
`HF_TOKEN` is set. Environment (notebook output): Python 3.13.9, torch 2.10.0+cu128, transformers 5.5.4, peft 0.20.0,
trl 1.10.0, bitsandbytes 0.49.2; "both hub revisions match run_config.json"; data archive sha256 OK.

**Shared GPU; the ft16 wait.** Attempt 1 shared the L4 with exp-041 (session.md: exp-044 launched "sharing GPU with
exp-041"), and exp-038 was launched on the same L4 at 07:10 and 07:28 UTC (session.md). The peak-VRAM column is the
whole GPU, not exp-044's footprint. The free-VRAM gate refused `ft16_qwen2_5_1_5b_instruct` 112 times (rc 4, every
120 s, 08:57:25 → 12:43:41 UTC, about 3.8 h): "refusing canary qwen2_5_1_5b_instruct/ft_fp16: 5.0 GiB free on the GPU
(22.5 total, 17.5 in use by other processes), need >= 6 GiB. Nothing was started" (executed notebook). The other
process holding the ~17.5 GiB is exp-038 per the lead's observation; the files here record only the usage, not the
process. At 12:45:41 the gate passed with 22 GiB free and the step ran. No other step exited 4. In attempt 2's notebook output the
gate passed with 4-7 GiB free for the 4-bit MetaQA decodes (4 needed) and 7-22 GiB for the fp16 steps (6 needed). Process-level training peaks (training `metrics.json`):
Qwen2.5-1.5B 2.49 GiB, SmolLM2-1.7B 1.622 GiB, under the 3.5-5 GiB estimate.

## Gates (all `ok: true`)

- **Training** (`<model>/train_gate.json`, 12/12 checks true per model): pool sha256, 2,000 rows, hop counts, eval
  overlap, 4-bit, model id, global step, seed, ceiling, commit, clean tree, not a dry run. From each training
  `metrics.json`: 2,000 rows (1461/413/126), overlap 0 of 600 eval ids, global step 250, seed 42, LoRA r=16 / alpha 32
  on q/k/v/o/gate/up/down_proj.

  | model | parameters (base) | trainable LoRA | train_runtime s | train_loss |
  |---|---|---|---|---|
  | Qwen2.5-1.5B-Instruct | 1,543,714,304 | 18,464,768 | 2637.50 | 0.58753 |
  | SmolLM2-1.7B-Instruct | 1,711,376,384 | 18,087,936 | 2268.04 | 0.69936 |

  The trainable counts equal the README's derived 18.46M / 18.09M.
- **Canaries** (20 rows each, `<model>/canary_{prompted,ft_4bit,ft_fp16}/gate.json`, 6 total): every one 0 empty,
  0 degenerate, 0 at `max_new_tokens`.
- **Full MuSiQue decodes** (`decode_gate.json` and decomposer `metrics.json`): every arm 600 rows (200/200/200),
  600 distinct ids, 0 empty, 0 degenerate, 45/45 anchor prompts, retrieval sha256 checked. Rows at
  `max_new_tokens` (reported, never blocking): Qwen prompted 1, SmolLM2 prompted 38, every fine-tuned arm 0.
  Adapter arms: few-shot source `none` 600/600 and prompt-parity mismatches `[]`; prompted arms: `reranked` 600/600.
  Every `eval_metrics.json` has `total_evaluated` 600 and `missing_gold_count` 0.
- **Full MetaQA decodes**: every arm 750 rows (250/hop), 0 empty, 0 degenerate, 0 at `max_new_tokens`; ft arms
  few-shot `none` 750/750 and parity mismatches `[]`, prompted arms `similarity` 750/750. The drawn eval set is
  identical to exp-039's committed manifest ("eval set identical to exp-039's committed manifest", notebook output).

## Results

Direction: first system minus second. Higher is better for Break EM, SARI, chain validity and hop-count EM; lower is
better for GED and under-/over-decomposition. Non-significant means "not distinguishable", never "equal" (ADR 0036
item 4). Every number below is read from `compare_metrics.json` or `metaqa_metrics.json`.

### Report card per arm (placement_means, overall)

| arm | Break EM | SARI | GED | chain validity | hop-count EM | under | over |
|---|---|---|---|---|---|---|---|
| `qwen2_5_1_5b_instruct_prompted` | 0.0233 | 0.4587 | 0.7025 | 0.4211 | 0.2783 | 0.6250 | 0.0967 |
| `qwen2_5_1_5b_instruct_ft_4bit` | 0.0550 | 0.5986 | 0.3807 | 0.9719 | 0.6967 | 0.2317 | 0.0717 |
| `qwen2_5_1_5b_instruct_ft_fp16` | 0.0700 | 0.6086 | 0.3772 | 0.9729 | 0.6917 | 0.2433 | 0.0650 |
| `smollm2_1_7b_instruct_prompted` | 0.0100 | 0.4933 | 0.6315 | 0.3724 | 0.3150 | 0.4867 | 0.1983 |
| `smollm2_1_7b_instruct_ft_4bit` | 0.0617 | 0.6099 | 0.4036 | 0.9651 | 0.6183 | 0.3083 | 0.0733 |
| `smollm2_1_7b_instruct_ft_fp16` | 0.0617 | 0.5978 | 0.4208 | 0.9556 | 0.5833 | 0.3617 | 0.0550 |
| `exp015_mistral7b_prompted_fp16` | 0.0350 | 0.5785 | 0.4699 | 0.9694 | 0.5433 | 0.2333 | 0.2233 |
| `exp020_mistral7b_prompted_4bit` | 0.0400 | 0.5768 | 0.4816 | 0.9624 | 0.5217 | 0.1733 | 0.3050 |
| `exp021_qwen2_5_7b_prompted_4bit` | 0.0550 | 0.5720 | 0.4694 | 0.9210 | 0.5533 | 0.2933 | 0.1533 |
| `exp022_qwen2_5_14b_prompted_4bit` | 0.0333 | 0.5795 | 0.4605 | 0.9838 | 0.6167 | 0.1017 | 0.2817 |
| `exp027_qwen3_5_9b_prompted_4bit` | 0.0550 | 0.5984 | 0.4838 | 0.8471 | 0.5700 | 0.1350 | 0.2950 |
| `exp026_mistral7b_ft_fp16` | 0.0967 | 0.6804 | 0.3191 | 0.9750 | 0.7033 | 0.2583 | 0.0383 |
| `exp036_qwen3_5_9b_ft_4bit` | 0.0850 | 0.6866 | 0.3060 | 0.9892 | 0.7350 | 0.2217 | 0.0433 |
| `exp036_qwen3_5_9b_ft_fp16` | 0.0983 | 0.6982 | 0.2935 | 0.9930 | 0.7500 | 0.1900 | 0.0600 |

### exp-044 arms per hop (placement_means)

| arm | hop | Break EM | SARI | GED | chain validity | hop-count EM | under | over |
|---|---|---|---|---|---|---|---|---|
| `qwen2_5_1_5b_instruct_prompted` | 2 | 0.0650 | 0.5242 | 0.5811 | 0.4620 | 0.5050 | 0.3950 | 0.1000 |
| `qwen2_5_1_5b_instruct_prompted` | 3 | 0.0000 | 0.4196 | 0.7447 | 0.4147 | 0.1950 | 0.6900 | 0.1150 |
| `qwen2_5_1_5b_instruct_prompted` | 4 | 0.0050 | 0.4322 | 0.7817 | 0.3866 | 0.1350 | 0.7900 | 0.0750 |
| `qwen2_5_1_5b_instruct_ft_4bit` | 2 | 0.1300 | 0.6471 | 0.2748 | 0.9875 | 0.9450 | 0.0000 | 0.0550 |
| `qwen2_5_1_5b_instruct_ft_4bit` | 3 | 0.0250 | 0.5671 | 0.4163 | 0.9667 | 0.6950 | 0.2300 | 0.0750 |
| `qwen2_5_1_5b_instruct_ft_4bit` | 4 | 0.0100 | 0.5816 | 0.4509 | 0.9615 | 0.4500 | 0.4650 | 0.0850 |
| `qwen2_5_1_5b_instruct_ft_fp16` | 2 | 0.1650 | 0.6680 | 0.2640 | 0.9900 | 0.9500 | 0.0050 | 0.0450 |
| `qwen2_5_1_5b_instruct_ft_fp16` | 3 | 0.0350 | 0.5719 | 0.4115 | 0.9567 | 0.6700 | 0.2750 | 0.0550 |
| `qwen2_5_1_5b_instruct_ft_fp16` | 4 | 0.0100 | 0.5859 | 0.4561 | 0.9719 | 0.4550 | 0.4500 | 0.0950 |
| `smollm2_1_7b_instruct_prompted` | 2 | 0.0300 | 0.5301 | 0.5327 | 0.3712 | 0.5500 | 0.2150 | 0.2350 |
| `smollm2_1_7b_instruct_prompted` | 3 | 0.0000 | 0.4742 | 0.6710 | 0.4121 | 0.2300 | 0.5700 | 0.2000 |
| `smollm2_1_7b_instruct_prompted` | 4 | 0.0000 | 0.4756 | 0.6908 | 0.3340 | 0.1650 | 0.6750 | 0.1600 |
| `smollm2_1_7b_instruct_ft_4bit` | 2 | 0.1550 | 0.6733 | 0.2596 | 0.9950 | 0.9050 | 0.0000 | 0.0950 |
| `smollm2_1_7b_instruct_ft_4bit` | 3 | 0.0300 | 0.5840 | 0.4470 | 0.9542 | 0.6050 | 0.3350 | 0.0600 |
| `smollm2_1_7b_instruct_ft_4bit` | 4 | 0.0000 | 0.5724 | 0.5041 | 0.9463 | 0.3450 | 0.5900 | 0.0650 |
| `smollm2_1_7b_instruct_ft_fp16` | 2 | 0.1500 | 0.6626 | 0.2628 | 0.9500 | 0.9550 | 0.0000 | 0.0450 |
| `smollm2_1_7b_instruct_ft_fp16` | 3 | 0.0300 | 0.5697 | 0.4761 | 0.9408 | 0.5250 | 0.4150 | 0.0600 |
| `smollm2_1_7b_instruct_ft_fp16` | 4 | 0.0050 | 0.5613 | 0.5236 | 0.9758 | 0.2700 | 0.6700 | 0.0600 |

### Primary families (ft_4bit minus prompted, Holm within family)

**F1_qwen2_5_1_5b_overall** (`qwen2_5_1_5b_instruct_ft_vs_prompted`): 7 tests, 6 significant uncorrected, 6 Holm-significant.

| stratum | term | difference | p | p basis | Holm p | Holm |
|---|---|---|---|---|---|---|
| overall | break_exact_match | +0.0317 | 2.1e-05 | mcnemar_exact | 4.2e-05 | yes |
| overall | sari | +0.1400 | 1.36e-65 | paired_t | 6.82e-65 | yes |
| overall | ged | -0.3218 | 1.54e-121 | paired_t | 1.08e-120 | yes |
| overall | chain_validity | +0.5508 | 1.71e-109 | paired_t | 1.02e-108 | yes |
| overall | hop_count_exact_match | +0.4183 | 2.95e-56 | mcnemar_exact | 1.18e-55 | yes |
| overall | under_decomposition | -0.3933 | 1.65e-54 | mcnemar_exact | 4.96e-54 | yes |
| overall | over_decomposition | -0.0250 | 0.137 | mcnemar_exact | 0.137 | no |

**F2_qwen2_5_1_5b_per_hop** (`qwen2_5_1_5b_instruct_ft_vs_prompted`): 21 tests, 16 significant uncorrected, 16 Holm-significant.

| stratum | term | difference | p | p basis | Holm p | Holm |
|---|---|---|---|---|---|---|
| 2 | break_exact_match | +0.0650 | 0.000977 | mcnemar_exact | 0.00586 | yes |
| 2 | sari | +0.1229 | 3.7e-15 | paired_t | 3.33e-14 | yes |
| 2 | ged | -0.3063 | 5.58e-33 | paired_t | 8.94e-32 | yes |
| 2 | chain_validity | +0.5255 | 5.46e-35 | paired_t | 9.29e-34 | yes |
| 2 | hop_count_exact_match | +0.4400 | 1.4e-23 | mcnemar_exact | 1.68e-22 | yes |
| 2 | under_decomposition | -0.3950 | 3.31e-24 | mcnemar_exact | 4.3e-23 | yes |
| 2 | over_decomposition | -0.0450 | 0.136 | mcnemar_exact | 0.544 | no |
| 3 | break_exact_match | +0.0250 | 0.0625 | mcnemar_exact | 0.312 | no |
| 3 | sari | +0.1476 | 3.43e-25 | paired_t | 4.8e-24 | yes |
| 3 | ged | -0.3284 | 8.48e-44 | paired_t | 1.7e-42 | yes |
| 3 | chain_validity | +0.5519 | 9.36e-38 | paired_t | 1.68e-36 | yes |
| 3 | hop_count_exact_match | +0.5000 | 1.92e-22 | mcnemar_exact | 1.92e-21 | yes |
| 3 | under_decomposition | -0.4600 | 1.59e-22 | mcnemar_exact | 1.75e-21 | yes |
| 3 | over_decomposition | -0.0400 | 0.229 | mcnemar_exact | 0.688 | no |
| 4 | break_exact_match | +0.0050 | 1 | mcnemar_exact | 1 | no |
| 4 | sari | +0.1495 | 6.14e-33 | paired_t | 9.22e-32 | yes |
| 4 | ged | -0.3309 | 3.84e-51 | paired_t | 8.06e-50 | yes |
| 4 | chain_validity | +0.5749 | 5.31e-40 | paired_t | 1.01e-38 | yes |
| 4 | hop_count_exact_match | +0.3150 | 2.46e-13 | mcnemar_exact | 1.96e-12 | yes |
| 4 | under_decomposition | -0.3250 | 9.04e-13 | mcnemar_exact | 6.33e-12 | yes |
| 4 | over_decomposition | +0.0100 | 0.845 | mcnemar_exact | 1 | no |

**F1_smollm2_1_7b_overall** (`smollm2_1_7b_instruct_ft_vs_prompted`): 7 tests, 7 significant uncorrected, 7 Holm-significant.

| stratum | term | difference | p | p basis | Holm p | Holm |
|---|---|---|---|---|---|---|
| overall | break_exact_match | +0.0517 | 7.92e-09 | mcnemar_exact | 7.92e-09 | yes |
| overall | sari | +0.1166 | 8.46e-43 | paired_t | 4.23e-42 | yes |
| overall | ged | -0.2279 | 3.05e-82 | paired_t | 1.83e-81 | yes |
| overall | chain_validity | +0.5927 | 6.45e-125 | paired_t | 4.52e-124 | yes |
| overall | hop_count_exact_match | +0.3033 | 3.38e-31 | mcnemar_exact | 1.35e-30 | yes |
| overall | under_decomposition | -0.1783 | 1.13e-13 | mcnemar_exact | 3.38e-13 | yes |
| overall | over_decomposition | -0.1250 | 1.99e-12 | mcnemar_exact | 3.98e-12 | yes |

**F2_smollm2_1_7b_per_hop** (`smollm2_1_7b_instruct_ft_vs_prompted`): 21 tests, 19 significant uncorrected, 18 Holm-significant.

| stratum | term | difference | p | p basis | Holm p | Holm |
|---|---|---|---|---|---|---|
| 2 | break_exact_match | +0.1250 | 4.17e-07 | mcnemar_exact | 3.76e-06 | yes |
| 2 | sari | +0.1431 | 8.23e-18 | paired_t | 1.23e-16 | yes |
| 2 | ged | -0.2731 | 4.53e-32 | paired_t | 8.16e-31 | yes |
| 2 | chain_validity | +0.6238 | 6.87e-47 | paired_t | 1.37e-45 | yes |
| 2 | hop_count_exact_match | +0.3550 | 8.45e-17 | mcnemar_exact | 1.1e-15 | yes |
| 2 | under_decomposition | -0.2150 | 2.27e-13 | mcnemar_exact | 2.5e-12 | yes |
| 2 | over_decomposition | -0.1400 | 4.06e-05 | mcnemar_exact | 0.000243 | yes |
| 3 | break_exact_match | +0.0300 | 0.0312 | mcnemar_exact | 0.0938 | no |
| 3 | sari | +0.1099 | 1.24e-12 | paired_t | 1.24e-11 | yes |
| 3 | ged | -0.2241 | 2.41e-27 | paired_t | 3.97e-26 | yes |
| 3 | chain_validity | +0.5421 | 5.93e-35 | paired_t | 1.13e-33 | yes |
| 3 | hop_count_exact_match | +0.3750 | 3.28e-14 | mcnemar_exact | 3.93e-13 | yes |
| 3 | under_decomposition | -0.2350 | 1.46e-06 | mcnemar_exact | 1.17e-05 | yes |
| 3 | over_decomposition | -0.1400 | 1.51e-05 | mcnemar_exact | 0.000106 | yes |
| 4 | break_exact_match | +0.0000 | 1 | mcnemar_exact | 1 | no |
| 4 | sari | +0.0968 | 6.04e-17 | paired_t | 8.46e-16 | yes |
| 4 | ged | -0.1867 | 2.33e-27 | paired_t | 3.97e-26 | yes |
| 4 | chain_validity | +0.6122 | 1.52e-47 | paired_t | 3.19e-46 | yes |
| 4 | hop_count_exact_match | +0.1800 | 5.57e-05 | mcnemar_exact | 0.000279 | yes |
| 4 | under_decomposition | -0.0850 | 0.0639 | mcnemar_exact | 0.128 | no |
| 4 | over_decomposition | -0.0950 | 0.000878 | mcnemar_exact | 0.00351 | yes |

### Context pairs (overall, uncorrected; a minus b; `*` = p < 0.05)

| pair | confound | Break EM | SARI | GED | chain validity | hop-count EM | under | over |
|---|---|---|---|---|---|---|---|---|
| `qwen2_5_1_5b_instruct_ft_fp16` minus `qwen2_5_1_5b_instruct_prompted` | precision differs (fp16 vs 4-bit) - the shape of exp-026 vs exp-020 | +0.0467* | +0.1499* | -0.3253* | +0.5518* | +0.4133* | -0.3817* | -0.0317 |
| `smollm2_1_7b_instruct_ft_fp16` minus `smollm2_1_7b_instruct_prompted` | precision differs (fp16 vs 4-bit) | +0.0517* | +0.1045* | -0.2107* | +0.5831* | +0.2683* | -0.1250* | -0.1433* |
| `qwen2_5_1_5b_instruct_ft_fp16` minus `qwen2_5_1_5b_instruct_ft_4bit` | none: the same adapter at two precisions | +0.0150* | +0.0100* | -0.0035 | +0.0010 | -0.0050 | +0.0117 | -0.0067 |
| `smollm2_1_7b_instruct_ft_fp16` minus `smollm2_1_7b_instruct_ft_4bit` | none: the same adapter at two precisions | +0.0000 | -0.0121* | +0.0173* | -0.0096 | -0.0350 | +0.0533* | -0.0183 |
| `qwen2_5_1_5b_instruct_prompted` minus `exp021_qwen2_5_7b_prompted_4bit` | size only (family, prompt, precision, pool held): the Qwen2.5 size line | -0.0317* | -0.1134* | +0.2331* | -0.4999* | -0.2750* | +0.3317* | -0.0567* |
| `smollm2_1_7b_instruct_prompted` minus `qwen2_5_1_5b_instruct_prompted` | family AND size (1.71B vs 1.54B) AND training data move together | -0.0133 | +0.0346* | -0.0710* | -0.0487* | +0.0367 | -0.1383* | +0.1017* |
| `smollm2_1_7b_instruct_ft_4bit` minus `qwen2_5_1_5b_instruct_ft_4bit` | family AND size move together | +0.0067 | +0.0113 | +0.0229* | -0.0068 | -0.0783* | +0.0767* | +0.0017 |

### MetaQA compile-execute per arm and hop (`metaqa_metrics.json` per_arm; n = 250 per hop)

| arm | hop | compiled | executed | strict EM [95% CI] | lenient EM (repaired items) | compile failures |
|---|---|---|---|---|---|---|
| `qwen2_5_1_5b_instruct_prompted` | 1 | 0.568 | 0.360 | 0.332 [0.276, 0.392] | 0.332 (0) | cannot_infer_relation 71, unsupported_template 37 |
| `qwen2_5_1_5b_instruct_prompted` | 2 | 0.532 | 0.240 | 0.200 [0.152, 0.248] | 0.200 (0) | cannot_infer_relation 41, unsupported_template 71, type_mismatch 5 |
| `qwen2_5_1_5b_instruct_prompted` | 3 | 0.576 | 0.360 | 0.216 [0.164, 0.268] | 0.216 (1) | unsupported_template 64, cannot_infer_relation 41, type_mismatch 1 |
| `qwen2_5_1_5b_instruct_ft` | 1 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | cannot_infer_relation 136, unsupported_template 114 |
| `qwen2_5_1_5b_instruct_ft` | 2 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | cannot_infer_relation 147, unsupported_template 103 |
| `qwen2_5_1_5b_instruct_ft` | 3 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | unsupported_template 209, cannot_infer_relation 41 |
| `smollm2_1_7b_instruct_prompted` | 1 | 0.556 | 0.452 | 0.364 [0.304, 0.424] | 0.364 (1) | unsupported_template 69, cannot_infer_relation 39, type_mismatch 3 |
| `smollm2_1_7b_instruct_prompted` | 2 | 0.648 | 0.464 | 0.440 [0.380, 0.504] | 0.440 (1) | unsupported_template 27, type_mismatch 46, cannot_infer_relation 15 |
| `smollm2_1_7b_instruct_prompted` | 3 | 0.584 | 0.480 | 0.452 [0.392, 0.512] | 0.452 (8) | unsupported_template 23, cannot_infer_relation 31, type_mismatch 50 |
| `smollm2_1_7b_instruct_ft` | 1 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | cannot_infer_relation 110, unsupported_template 140 |
| `smollm2_1_7b_instruct_ft` | 2 | 0.004 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | cannot_infer_relation 118, unsupported_template 131 |
| `smollm2_1_7b_instruct_ft` | 3 | 0.012 | 0.000 | 0.000 [0.000, 0.000] | 0.000 (0) | unsupported_template 222, cannot_infer_relation 25 |

### MetaQA primary family (ft minus prompted, strict EM, exact McNemar, Holm m = 6)

| model | hop | ft EM | prompted EM | difference | only ft / only prompted | p | Holm p | Holm | lenient: Holm p, Holm |
|---|---|---|---|---|---|---|---|---|---|
| `qwen2_5_1_5b_instruct` | 1 | 0.000 | 0.332 | -0.332 | 0 / 83 | 2.07e-25 | 6.2e-25 | yes | 6.2e-25, yes |
| `qwen2_5_1_5b_instruct` | 2 | 0.000 | 0.200 | -0.200 | 0 / 50 | 1.78e-15 | 1.78e-15 | yes | 1.78e-15, yes |
| `qwen2_5_1_5b_instruct` | 3 | 0.000 | 0.216 | -0.216 | 0 / 54 | 1.11e-16 | 2.22e-16 | yes | 2.22e-16, yes |
| `smollm2_1_7b_instruct` | 1 | 0.000 | 0.364 | -0.364 | 0 / 91 | 8.08e-28 | 3.23e-27 | yes | 3.23e-27, yes |
| `smollm2_1_7b_instruct` | 2 | 0.000 | 0.440 | -0.440 | 0 / 110 | 1.54e-33 | 7.7e-33 | yes | 7.7e-33, yes |
| `smollm2_1_7b_instruct` | 3 | 0.000 | 0.452 | -0.452 | 0 / 113 | 1.93e-34 | 1.16e-33 | yes | 1.16e-33, yes |

## Reading (what the files support, and what they do not)

- **MuSiQue, fine-tune vs prompting, per model (pre-registered).** Qwen2.5-1.5B: 6 of 7 overall tests are
  Holm-significant, every one in the fine-tune's favour; over-decomposition (−0.0250) is not distinguishable. Per hop,
  16/21. SmolLM2-1.7B: 7/7 overall and 18/21 per hop, all Holm-significant cells in the fine-tune's favour. The
  per-hop cells that are not significant include Break EM at hops 3 and 4 for both models.
- **Where the gain comes from is partly format.** The prompted small arms have chain validity 0.4211 (Qwen) and
  0.3724 (SmolLM2) and under-decomposition 0.625 / 0.4867; every 7-14B arm in the placement table has chain validity
  ≥ 0.8471. The fine-tuned small arms reach 0.9719 / 0.9651. Whether the remaining gain is semantic is not tested here.
  This is a reading of the descriptive table, not a test.
- **Placement beside the 7-14B arms (descriptive, no test).** The 4-bit fine-tuned small models sit below exp-026
  (Mistral-7B fine-tune, fp16) and exp-036 (Qwen3.5-9B fine-tune) on Break EM, SARI and GED, and above every
  7-14B *prompted* arm on SARI and GED. On hop-count EM the Qwen2.5-1.5B fine-tune (0.6967) is close to exp-026
  (0.7033); SmolLM2's (0.6183) is lower.
- **Size, the one clean contrast (context, uncorrected).** Qwen2.5-1.5B prompting minus Qwen2.5-7B prompting (exp-021):
  worse on Break EM, SARI, GED, chain validity, hop-count EM and under-decomposition (all p < 0.05); lower
  over-decomposition (−0.0567), which comes with far more under-decomposition (+0.3317).
- **Precision (context, uncorrected).** The same adapter at fp16 vs 4-bit: Qwen +0.0150 Break EM and +0.0100 SARI
  (p < 0.05), the other five not distinguishable; SmolLM2 −0.0121 SARI, +0.0173 GED, +0.0533 under-decomposition
  (p < 0.05), the other four not distinguishable. The two models move in opposite directions on SARI.
- **Family (context, uncorrected; family, size and training data move together).** Fine-tuned SmolLM2 minus fine-tuned
  Qwen: hop-count EM −0.0783 and under-decomposition +0.0767, GED +0.0229 (p < 0.05); Break EM, SARI, chain validity
  and over-decomposition not distinguishable. Never call this a family effect (README).
- **MetaQA (pre-registered family, 6/6 Holm-significant, all favouring prompting).** Both fine-tuned arms score strict
  EM 0.000 at every hop, and lenient EM equals strict EM in every cell of every arm. They fail at compile: compiled
  0.000 / 0.000 / 0.000 (Qwen) and 0.000 / 0.004 / 0.012 (SmolLM2), with `cannot_infer_relation` and
  `unsupported_template` as the reasons. Their decompositions are in MuSiQue's `entity >> relation` form: the
  `decomposition` field contains `>>` in 737/750 rows (Qwen ft) and 742/750 rows (SmolLM2 ft), and in 0/750 rows of
  either prompted arm (counted locally in the four `results.json` files from Drive). This is the failure mode exp-039
  recorded for its MuSiQue-trained adapters (PR #79). The result shows that a MuSiQue-trained adapter does not emit a
  form the strict MetaQA compiler accepts; it does not show whether the decompositions are semantically worse.
  exp-043's post-hoc mechanical repair (PR #78) was not applied to these outputs.
- **What this does not show.** n = 1 training seed per model (exp-041 measured seed spread only on Mistral-7B). No
  Qwen2.5-7B fine-tune exists, so there is no fine-tuned size contrast within a family. Nothing here licenses "the
  gain holds across sizes" beyond reading the two per-model verdicts side by side (ADR 0050, Consequences).

## Break re-score (contabo, descriptive)

Launched 2026-12-09 14:44 CET on contabo (`~/thesis/Thesis---QAv2/.worktrees/exp-044-rescore`, detached at 01b03a3, clean tree) with `PY=~/thesis/.venv/bin/python bash experiments/exp-044/run.sh break_rescore` in tmux session `exp044rescore`. Inputs: the six `eval_per_item.json` from Drive; their sha256 equal the `compare_metrics.json` inputs. **Not finished when this PR was opened** (still running after ~1.6 h, as exp-042's slowest arms took ~6,900 s). Output will be at `runs/exp-044/break_rescore{,_fp16}/` there; the numbers land in a follow-up commit.
