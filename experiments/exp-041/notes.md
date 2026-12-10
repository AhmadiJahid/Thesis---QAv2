# exp-041 — training-seed variance of the pool-only fine-tune: run note

ADR 0047; plan in `run_config.json` (committed before the run), design in `README.md`. Run on Colab
(NVIDIA L4, 23,034 MiB, driver 580.82.07, compute capability 8.9) on 2026-12-09 from commit
`e6fd804a60ba69887e8aee5435cdbff84985fcd0` (Drive `MyDrive/thesis-exp-041/launch_sha.txt`; every step in
`colab_steps.jsonl`, every training and decomposer snapshot records it with `git.dirty: false`).

**Committed here:** `compare_metrics.json`, copied unchanged from Drive `MyDrive/thesis-exp-041/compare_metrics.json`
(sha256 `2722d458…42048ad`), written on Colab by `compare.py` (`run.sh compare`, rc=0). It records
`git_head_at_compute` e6fd804, `run_config_sha256` `3087b88b…acef46` and `evaluator_sha256` `b3901a32…e6c9e`;
both equal the sha256 of the files at e6fd804 (checked locally with `git show e6fd804:<path> | sha256sum`).
`run_configs/` holds, per seed, the training `config.json` and `metrics.json`
(`runs/exp-041/seed{S}/train/<ts>/`) and the decomposer `config.json` (`runs/exp-041/seed{S}/decomposer/<ts>/`), plus the
prompting re-run's decomposer `config.json`. `compare.py` was not re-run locally.

**Not copied (heavy or bulk):** the three adapters (`runs/exp-041/seed{S}/train/<ts>/adapter/`, over the ~10 MB
connector limit, not hashed), every `results.json`, `eval_per_item.json` and the per-prompt logs. They stay on
Drive under `MyDrive/thesis-exp-041/runs/exp-041/`. The laptop's ignored `runs/exp-041/` holds
`compare_metrics.json`, `colab_steps.jsonl`, `compare.log`, the step logs, the train/decode/canary gate JSONs, the
decomposer `metrics.json` of each full decode, `driver.log`, `session.md` and the executed notebook.

## Completion (Drive `runs/exp-041/colab_steps.jsonl`)

| step | rc | wall s | sampled peak MiB (whole GPU) | run dir |
|---|---|---|---|---|
| canary_prompted | 0 | 158 | 19,142 | `canary/prompted/decomposer/20261209_015241` |
| train_43 | 0 | 3,299 | 13,760 | `seed43/train/20261209_015517` |
| eval_43 | 0 | 1,505 | 14,366 | `seed43/decomposer/20261209_025117` |
| train_44 | 0 | 3,109 | 10,476 | `seed44/train/20261209_031521` |
| eval_44 | 0 | 1,747 | 19,222 | `seed44/decomposer/20261209_040830` |
| train_42 | 0 | 3,071 | 7,220 | `seed42/train/20261209_043618` |
| eval_42 | 0 | 1,735 | 15,966 | `seed42/decomposer/20261209_052828` |
| prompted | 0 | 4,158 | 16,500 | `prompted_exp015_rerun/decomposer/20261209_055625` |
| compare | 0 | 6 | 1,576 | — |

One launch, attempt 1 (`thesis-colab-runs/exp-041/driver.log`), no step re-run. Data setup: archive sha256
`33c6072f…717d94` OK, all requested paths present (`logs/setup_data.log`).

**Shared GPU.** The run shared the L4 with other jobs, so the peak-VRAM column is the whole GPU, not exp-041's
footprint. Drive `thesis-colab-runs/session.md`: exp-041 launched at 01:51:38 UTC "setup while 039 finishes"
(`logs/gpu.txt` shows 4,790 MiB in use at launch; per exp-039's run note, PR #79, this was during its mistral_ft arm); exp-044 launched at
03:23:03 UTC "sharing GPU with exp-041" (during train_44, which started at 03:15:21). The same file lists an exp-040 launch on the L4 at
00:20:04 UTC; these files do not show whether it was still running during exp-041. The free-VRAM gate passed
before every GPU step (step logs): training needed ≥ 6 GiB and had 17 (seed 43), 22 (seed 44), 20 (seed 42);
canaries and decodes needed ≥ 15.5 GiB and had 17–22. No step exited 4.

**Environment.** Unpatched: the executed notebook's 18 cell sources are identical to
`notebooks/exp-041_ft_seed_variance_colab.ipynb` at e6fd804 (checked locally), and no cell errored. Its own cells
skip the Drive mount when Drive is already mounted and use `HF_TOKEN` from the environment when it is set. `logs/environment.json`:
Python 3.13.9, torch 2.10.0+cu128, transformers 5.5.4, peft 0.20.0, trl 1.10.0, bitsandbytes 0.49.2, bf16 supported.

## Gates (all `ok: true`)

- **Training** (`seed{S}/train_gate.json`, all 12 checks true for each seed): pool sha256, 2,000 rows, hop counts,
  eval overlap, 4-bit, model id, global step, seed, ceiling, commit, clean tree, not a dry run. From each training
  `metrics.json`: 2,000 rows (1461/413/126), overlap 0 of 600 eval ids, global step 250, Mistral-7B+LoRA
  7,289,966,592 parameters under the 1.5e10 ceiling.

  | seed | train_runtime s | train_loss | peak GPU GiB (process) |
  |---|---|---|---|
  | 43 | 3274.96 | 0.36025 | 5.034 |
  | 44 | 3088.48 | 0.35931 | 5.034 |
  | 42 | 3050.15 | 0.35911 | 5.035 |

- **Canaries** (20 rows each, `canary/*/gate.json`): prompted 0 empty, 1 at `max_new_tokens` (ceiling 1);
  each adapter canary 0 empty, 0 at `max_new_tokens`, prompt parity true.
- **Full decodes** (`decode_gate.json` and decomposer `metrics.json`): every arm 600 rows (200/200/200),
  600 distinct ids, 0 empty, 45/45 anchor prompts. Rows at `max_new_tokens`: seeds 0/0/0, prompting re-run 24
  (ceiling 30). Adapter arms: few-shot source `none` 600/600, prompt-parity mismatches `[]`; prompting re-run:
  `reranked` 600/600. Each evaluator run logged "Evaluated 600 rows".

## Results (`compare_metrics.json`)

Direction is fine-tune minus prompting. Higher is better for break EM, SARI, chain validity and hop-count EM;
lower is better for GED, under- and over-decomposition. n = 3 training seeds: the spread is descriptive only.
Non-significant means "not distinguishable", never "equal" (ADR 0036 item 4).

### Per-seed families (each seed vs the same-GPU prompting re-run; 7 terms × overall + hops 2/3/4 = 28; Holm within family)

| family | pair | uncorrected significant | Holm significant |
|---|---|---|---|
| F_seed42 | ft_seed42 vs prompted_rerun | 19/28 | 18 |
| F_seed43 | ft_seed43 vs prompted_rerun | 22/28 | 20 |
| F_seed44 | ft_seed44 vs prompted_rerun | 21/28 | 17 |
| F_reference | stored exp-026 vs stored exp-015 (recomputed) | 19/28 | 18 |
| F2_seed42_vs_stored (secondary) | ft_seed42 vs stored exp-015 | 20/28 | 18 |
| F2_seed43_vs_stored (secondary) | ft_seed43 vs stored exp-015 | 23/28 | 21 |
| F2_seed44_vs_stored (secondary) | ft_seed44 vs stored exp-015 | 21/28 | 17 |

**Agreement with the reference** (`agreement_primary_vs_reference`, out of 28):

| seed | same sign | same uncorrected verdict | same Holm verdict |
|---|---|---|---|
| 42 | 25 | 26 | 28 |
| 43 | 25 | 25 | 26 |
| 44 | 25 | 24 | 27 |

Secondary (vs stored exp-015): same sign 25/25/25, same uncorrected 25/24/24, same Holm 28/25/27 (seeds 42/43/44).

**Cells holding across all seeds: 17/28** (rule: the reference is Holm-significant and every seed's primary pair has
the same sign and is Holm-significant in its own family). The reference has 18 Holm-significant cells; 17 of them
hold. The one that does not is hop-4 hop-count EM: reference +0.1900, seeds +0.1700 / +0.1550 / +0.1400, and seed 44's
is not Holm-significant. Every sign disagreement (9 seed-cells: hop-2 chain validity, hop-2 and hop-3
under-decomposition, hop-4 break EM) is on a cell that is not Holm-significant in the reference or in that seed.
The extra Holm-significant seed cells are seed 43's overall chain validity and hop-3 break EM; the reference is not
significant on either.

Per-cell differences (`*` = Holm-significant in its own family):

| stratum | term | exp-026 vs exp-015 (ref) | seed42 | seed43 | seed44 | holds |
|---|---|---|---|---|---|---|
| overall | break_exact_match | +0.0617 * | +0.0483 * | +0.0700 * | +0.0467 * | yes |
| overall | sari | +0.1018 * | +0.0951 * | +0.1029 * | +0.0956 * | yes |
| overall | ged | -0.1508 * | -0.1395 * | -0.1493 * | -0.1444 * | yes |
| overall | chain_validity | +0.0056 | +0.0126 | +0.0212 * | +0.0139 | no |
| overall | hop_count_exact_match | +0.1600 * | +0.1600 * | +0.1633 * | +0.1633 * | yes |
| overall | under_decomposition | +0.0250 | +0.0267 | +0.0317 | +0.0267 | no |
| overall | over_decomposition | -0.1850 * | -0.1867 * | -0.1950 * | -0.1900 * | yes |
| 2 | break_exact_match | +0.1300 * | +0.1200 * | +0.1450 * | +0.1200 * | yes |
| 2 | sari | +0.1226 * | +0.1144 * | +0.1417 * | +0.1260 * | yes |
| 2 | ged | -0.1203 * | -0.1096 * | -0.1361 * | -0.1265 * | yes |
| 2 | chain_validity | -0.0029 | +0.0021 | +0.0071 | -0.0029 | no |
| 2 | hop_count_exact_match | +0.1400 * | +0.1400 * | +0.1600 * | +0.1600 * | yes |
| 2 | under_decomposition | +0.0150 | +0.0000 | +0.0000 | +0.0000 | no |
| 2 | over_decomposition | -0.1550 * | -0.1400 * | -0.1600 * | -0.1600 * | yes |
| 3 | break_exact_match | +0.0500 | +0.0250 | +0.0550 * | +0.0250 | no |
| 3 | sari | +0.1081 * | +0.0883 * | +0.0945 * | +0.0851 * | yes |
| 3 | ged | -0.1688 * | -0.1523 * | -0.1632 * | -0.1599 * | yes |
| 3 | chain_validity | +0.0042 | +0.0075 | +0.0208 | +0.0158 | no |
| 3 | hop_count_exact_match | +0.1500 * | +0.1700 * | +0.1750 * | +0.1900 * | yes |
| 3 | under_decomposition | +0.0000 | +0.0000 | -0.0150 | -0.0300 | no |
| 3 | over_decomposition | -0.1500 * | -0.1700 * | -0.1600 * | -0.1600 * | yes |
| 4 | break_exact_match | +0.0050 | +0.0000 | +0.0100 | -0.0050 | no |
| 4 | sari | +0.0749 * | +0.0826 * | +0.0724 * | +0.0756 * | yes |
| 4 | ged | -0.1633 * | -0.1566 * | -0.1487 * | -0.1466 * | yes |
| 4 | chain_validity | +0.0156 | +0.0282 | +0.0357 | +0.0287 | no |
| 4 | hop_count_exact_match | +0.1900 * | +0.1700 * | +0.1550 * | +0.1400 | no |
| 4 | under_decomposition | +0.0600 | +0.0800 | +0.1100 | +0.1100 | no |
| 4 | over_decomposition | -0.2500 * | -0.2500 * | -0.2650 * | -0.2500 * | yes |

### Spread across training seeds (`spread_primary`: seeds 42 (Colab), 43, 44; gain vs the prompting re-run)

"values" are seeds 42 / 43 / 44. SD is the sample SD (ddof 1). Range = max − min.

| stratum | term | values | mean | SD | range [min, max] | gain values | gain mean | gain SD | gain range [min, max] |
|---|---|---|---|---|---|---|---|---|---|
| overall | break_exact_match | 0.0833 / 0.1050 / 0.0817 | 0.0900 | 0.0130 | 0.0233 [0.0817, 0.1050] | +0.0483 / +0.0700 / +0.0467 | +0.0550 | 0.0130 | 0.0233 [+0.0467, +0.0700] |
| overall | sari | 0.6738 / 0.6816 / 0.6743 | 0.6766 | 0.0044 | 0.0078 [0.6738, 0.6816] | +0.0951 / +0.1029 / +0.0956 | +0.0978 | 0.0044 | 0.0078 [+0.0951, +0.1029] |
| overall | ged | 0.3321 / 0.3223 / 0.3272 | 0.3272 | 0.0049 | 0.0098 [0.3223, 0.3321] | -0.1395 / -0.1493 / -0.1444 | -0.1444 | 0.0049 | 0.0098 [-0.1493, -0.1395] |
| overall | chain_validity | 0.9856 / 0.9942 / 0.9868 | 0.9889 | 0.0046 | 0.0086 [0.9856, 0.9942] | +0.0126 / +0.0212 / +0.0139 | +0.0159 | 0.0046 | 0.0086 [+0.0126, +0.0212] |
| overall | hop_count_exact_match | 0.7000 / 0.7033 / 0.7033 | 0.7022 | 0.0019 | 0.0033 [0.7000, 0.7033] | +0.1600 / +0.1633 / +0.1633 | +0.1622 | 0.0019 | 0.0033 [+0.1600, +0.1633] |
| overall | under_decomposition | 0.2617 / 0.2667 / 0.2617 | 0.2633 | 0.0029 | 0.0050 [0.2617, 0.2667] | +0.0267 / +0.0317 / +0.0267 | +0.0283 | 0.0029 | 0.0050 [+0.0267, +0.0317] |
| overall | over_decomposition | 0.0383 / 0.0300 / 0.0350 | 0.0344 | 0.0042 | 0.0083 [0.0300, 0.0383] | -0.1867 / -0.1950 / -0.1900 | -0.1906 | 0.0042 | 0.0083 [-0.1950, -0.1867] |
| 2 | break_exact_match | 0.2100 / 0.2350 / 0.2100 | 0.2183 | 0.0144 | 0.0250 [0.2100, 0.2350] | +0.1200 / +0.1450 / +0.1200 | +0.1283 | 0.0144 | 0.0250 [+0.1200, +0.1450] |
| 2 | sari | 0.7276 / 0.7550 / 0.7392 | 0.7406 | 0.0137 | 0.0273 [0.7276, 0.7550] | +0.1144 / +0.1417 / +0.1260 | +0.1274 | 0.0137 | 0.0273 [+0.1144, +0.1417] |
| 2 | ged | 0.2150 / 0.1886 / 0.1981 | 0.2006 | 0.0134 | 0.0264 [0.1886, 0.2150] | -0.1096 / -0.1361 / -0.1265 | -0.1241 | 0.0134 | 0.0264 [-0.1361, -0.1096] |
| 2 | chain_validity | 0.9900 / 0.9950 / 0.9850 | 0.9900 | 0.0050 | 0.0100 [0.9850, 0.9950] | +0.0021 / +0.0071 / -0.0029 | +0.0021 | 0.0050 | 0.0100 [-0.0029, +0.0071] |
| 2 | hop_count_exact_match | 0.9650 / 0.9850 / 0.9850 | 0.9783 | 0.0115 | 0.0200 [0.9650, 0.9850] | +0.1400 / +0.1600 / +0.1600 | +0.1533 | 0.0115 | 0.0200 [+0.1400, +0.1600] |
| 2 | under_decomposition | 0.0000 / 0.0000 / 0.0000 | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] | +0.0000 / +0.0000 / +0.0000 | +0.0000 | 0.0000 | 0.0000 [+0.0000, +0.0000] |
| 2 | over_decomposition | 0.0350 / 0.0150 / 0.0150 | 0.0217 | 0.0115 | 0.0200 [0.0150, 0.0350] | -0.1400 / -0.1600 / -0.1600 | -0.1533 | 0.0115 | 0.0200 [-0.1600, -0.1400] |
| 3 | break_exact_match | 0.0300 / 0.0600 / 0.0300 | 0.0400 | 0.0173 | 0.0300 [0.0300, 0.0600] | +0.0250 / +0.0550 / +0.0250 | +0.0350 | 0.0173 | 0.0300 [+0.0250, +0.0550] |
| 3 | sari | 0.6485 / 0.6547 / 0.6452 | 0.6495 | 0.0048 | 0.0094 [0.6452, 0.6547] | +0.0883 / +0.0945 / +0.0851 | +0.0893 | 0.0048 | 0.0094 [+0.0851, +0.0945] |
| 3 | ged | 0.3681 / 0.3572 / 0.3604 | 0.3619 | 0.0056 | 0.0109 [0.3572, 0.3681] | -0.1523 / -0.1632 / -0.1599 | -0.1585 | 0.0056 | 0.0109 [-0.1632, -0.1523] |
| 3 | chain_validity | 0.9817 / 0.9950 / 0.9900 | 0.9889 | 0.0067 | 0.0133 [0.9817, 0.9950] | +0.0075 / +0.0208 / +0.0158 | +0.0147 | 0.0067 | 0.0133 [+0.0075, +0.0208] |
| 3 | hop_count_exact_match | 0.6650 / 0.6700 / 0.6850 | 0.6733 | 0.0104 | 0.0200 [0.6650, 0.6850] | +0.1700 / +0.1750 / +0.1900 | +0.1783 | 0.0104 | 0.0200 [+0.1700, +0.1900] |
| 3 | under_decomposition | 0.2950 / 0.2800 / 0.2650 | 0.2800 | 0.0150 | 0.0300 [0.2650, 0.2950] | +0.0000 / -0.0150 / -0.0300 | -0.0150 | 0.0150 | 0.0300 [-0.0300, +0.0000] |
| 3 | over_decomposition | 0.0400 / 0.0500 / 0.0500 | 0.0467 | 0.0058 | 0.0100 [0.0400, 0.0500] | -0.1700 / -0.1600 / -0.1600 | -0.1633 | 0.0058 | 0.0100 [-0.1700, -0.1600] |
| 4 | break_exact_match | 0.0100 / 0.0200 / 0.0050 | 0.0117 | 0.0076 | 0.0150 [0.0050, 0.0200] | +0.0000 / +0.0100 / -0.0050 | +0.0017 | 0.0076 | 0.0150 [-0.0050, +0.0100] |
| 4 | sari | 0.6454 / 0.6352 / 0.6384 | 0.6397 | 0.0052 | 0.0102 [0.6352, 0.6454] | +0.0826 / +0.0724 / +0.0756 | +0.0769 | 0.0052 | 0.0102 [+0.0724, +0.0826] |
| 4 | ged | 0.4131 / 0.4210 / 0.4232 | 0.4191 | 0.0053 | 0.0100 [0.4131, 0.4232] | -0.1566 / -0.1487 / -0.1466 | -0.1506 | 0.0053 | 0.0100 [-0.1566, -0.1466] |
| 4 | chain_validity | 0.9850 / 0.9925 / 0.9855 | 0.9877 | 0.0042 | 0.0075 [0.9850, 0.9925] | +0.0282 / +0.0357 / +0.0287 | +0.0308 | 0.0042 | 0.0075 [+0.0282, +0.0357] |
| 4 | hop_count_exact_match | 0.4700 / 0.4550 / 0.4400 | 0.4550 | 0.0150 | 0.0300 [0.4400, 0.4700] | +0.1700 / +0.1550 / +0.1400 | +0.1550 | 0.0150 | 0.0300 [+0.1400, +0.1700] |
| 4 | under_decomposition | 0.4900 / 0.5200 / 0.5200 | 0.5100 | 0.0173 | 0.0300 [0.4900, 0.5200] | +0.0800 / +0.1100 / +0.1100 | +0.1000 | 0.0173 | 0.0300 [+0.0800, +0.1100] |
| 4 | over_decomposition | 0.0400 / 0.0250 / 0.0400 | 0.0350 | 0.0087 | 0.0150 [0.0250, 0.0400] | -0.2500 / -0.2650 / -0.2500 | -0.2550 | 0.0087 | 0.0150 [-0.2650, -0.2500] |

Overall gain, in one line per term (mean, SD, range): break EM +0.0550 (SD 0.0130, +0.0467 to +0.0700); SARI +0.0978
(0.0044, +0.0951 to +0.1029); GED −0.1444 (0.0049, −0.1493 to −0.1395); chain validity +0.0159 (0.0046, +0.0126 to
+0.0212); hop-count EM +0.1622 (0.0019, +0.1600 to +0.1633); under-decomposition +0.0283 (0.0029, +0.0267 to +0.0317);
over-decomposition −0.1906 (0.0042, −0.1950 to −0.1867). Same figures in `compare.log`.

### Secondary spread (`spread_secondary`: stored exp-026 (3090) in place of the Colab seed 42, seeds 43, 44; gain vs stored exp-015)

"values" are exp-026 stored / seed 43 / seed 44.

| stratum | term | values | mean | SD | range [min, max] | gain values | gain mean | gain SD | gain range [min, max] |
|---|---|---|---|---|---|---|---|---|---|
| overall | break_exact_match | 0.0967 / 0.1050 / 0.0817 | 0.0944 | 0.0118 | 0.0233 [0.0817, 0.1050] | +0.0617 / +0.0700 / +0.0467 | +0.0594 | 0.0118 | 0.0233 [+0.0467, +0.0700] |
| overall | sari | 0.6804 / 0.6816 / 0.6743 | 0.6788 | 0.0039 | 0.0073 [0.6743, 0.6816] | +0.1018 / +0.1031 / +0.0957 | +0.1002 | 0.0039 | 0.0073 [+0.0957, +0.1031] |
| overall | ged | 0.3191 / 0.3223 / 0.3272 | 0.3229 | 0.0041 | 0.0081 [0.3191, 0.3272] | -0.1508 / -0.1477 / -0.1427 | -0.1471 | 0.0041 | 0.0081 [-0.1508, -0.1427] |
| overall | chain_validity | 0.9750 / 0.9942 / 0.9868 | 0.9853 | 0.0097 | 0.0192 [0.9750, 0.9942] | +0.0056 / +0.0248 / +0.0175 | +0.0160 | 0.0097 | 0.0192 [+0.0056, +0.0248] |
| overall | hop_count_exact_match | 0.7033 / 0.7033 / 0.7033 | 0.7033 | 0.0000 | 0.0000 [0.7033, 0.7033] | +0.1600 / +0.1600 / +0.1600 | +0.1600 | 0.0000 | 0.0000 [+0.1600, +0.1600] |
| overall | under_decomposition | 0.2583 / 0.2667 / 0.2617 | 0.2622 | 0.0042 | 0.0083 [0.2583, 0.2667] | +0.0250 / +0.0333 / +0.0283 | +0.0289 | 0.0042 | 0.0083 [+0.0250, +0.0333] |
| overall | over_decomposition | 0.0383 / 0.0300 / 0.0350 | 0.0344 | 0.0042 | 0.0083 [0.0300, 0.0383] | -0.1850 / -0.1933 / -0.1883 | -0.1889 | 0.0042 | 0.0083 [-0.1933, -0.1850] |
| 2 | break_exact_match | 0.2200 / 0.2350 / 0.2100 | 0.2217 | 0.0126 | 0.0250 [0.2100, 0.2350] | +0.1300 / +0.1450 / +0.1200 | +0.1317 | 0.0126 | 0.0250 [+0.1200, +0.1450] |
| 2 | sari | 0.7355 / 0.7550 / 0.7392 | 0.7432 | 0.0103 | 0.0195 [0.7355, 0.7550] | +0.1226 / +0.1420 / +0.1263 | +0.1303 | 0.0103 | 0.0195 [+0.1226, +0.1420] |
| 2 | ged | 0.2047 / 0.1886 / 0.1981 | 0.1971 | 0.0081 | 0.0161 [0.1886, 0.2047] | -0.1203 / -0.1364 / -0.1269 | -0.1279 | 0.0081 | 0.0161 [-0.1364, -0.1203] |
| 2 | chain_validity | 0.9850 / 0.9950 / 0.9850 | 0.9883 | 0.0058 | 0.0100 [0.9850, 0.9950] | -0.0029 / +0.0071 / -0.0029 | +0.0004 | 0.0058 | 0.0100 [-0.0029, +0.0071] |
| 2 | hop_count_exact_match | 0.9650 / 0.9850 / 0.9850 | 0.9783 | 0.0115 | 0.0200 [0.9650, 0.9850] | +0.1400 / +0.1600 / +0.1600 | +0.1533 | 0.0115 | 0.0200 [+0.1400, +0.1600] |
| 2 | under_decomposition | 0.0150 / 0.0000 / 0.0000 | 0.0050 | 0.0087 | 0.0150 [0.0000, 0.0150] | +0.0150 / +0.0000 / +0.0000 | +0.0050 | 0.0087 | 0.0150 [+0.0000, +0.0150] |
| 2 | over_decomposition | 0.0200 / 0.0150 / 0.0150 | 0.0167 | 0.0029 | 0.0050 [0.0150, 0.0200] | -0.1550 / -0.1600 / -0.1600 | -0.1583 | 0.0029 | 0.0050 [-0.1600, -0.1550] |
| 3 | break_exact_match | 0.0550 / 0.0600 / 0.0300 | 0.0483 | 0.0161 | 0.0300 [0.0300, 0.0600] | +0.0500 / +0.0550 / +0.0250 | +0.0433 | 0.0161 | 0.0300 [+0.0250, +0.0550] |
| 3 | sari | 0.6678 / 0.6547 / 0.6452 | 0.6559 | 0.0113 | 0.0226 [0.6452, 0.6678] | +0.1081 / +0.0949 / +0.0855 | +0.0962 | 0.0113 | 0.0226 [+0.0855, +0.1081] |
| 3 | ged | 0.3496 / 0.3572 / 0.3604 | 0.3557 | 0.0056 | 0.0108 [0.3496, 0.3604] | -0.1688 / -0.1612 / -0.1580 | -0.1627 | 0.0056 | 0.0108 [-0.1688, -0.1580] |
| 3 | chain_validity | 0.9750 / 0.9950 / 0.9900 | 0.9867 | 0.0104 | 0.0200 [0.9750, 0.9950] | +0.0042 / +0.0242 / +0.0192 | +0.0158 | 0.0104 | 0.0200 [+0.0042, +0.0242] |
| 3 | hop_count_exact_match | 0.6450 / 0.6700 / 0.6850 | 0.6667 | 0.0202 | 0.0400 [0.6450, 0.6850] | +0.1500 / +0.1750 / +0.1900 | +0.1717 | 0.0202 | 0.0400 [+0.1500, +0.1900] |
| 3 | under_decomposition | 0.2950 / 0.2800 / 0.2650 | 0.2800 | 0.0150 | 0.0300 [0.2650, 0.2950] | +0.0000 / -0.0150 / -0.0300 | -0.0150 | 0.0150 | 0.0300 [-0.0300, +0.0000] |
| 3 | over_decomposition | 0.0600 / 0.0500 / 0.0500 | 0.0533 | 0.0058 | 0.0100 [0.0500, 0.0600] | -0.1500 / -0.1600 / -0.1600 | -0.1567 | 0.0058 | 0.0100 [-0.1600, -0.1500] |
| 4 | break_exact_match | 0.0150 / 0.0200 / 0.0050 | 0.0133 | 0.0076 | 0.0150 [0.0050, 0.0200] | +0.0050 / +0.0100 / -0.0050 | +0.0033 | 0.0076 | 0.0150 [-0.0050, +0.0100] |
| 4 | sari | 0.6378 / 0.6352 / 0.6384 | 0.6372 | 0.0017 | 0.0032 [0.6352, 0.6384] | +0.0749 / +0.0723 / +0.0755 | +0.0742 | 0.0017 | 0.0032 [+0.0723, +0.0755] |
| 4 | ged | 0.4031 / 0.4210 / 0.4232 | 0.4158 | 0.0110 | 0.0200 [0.4031, 0.4232] | -0.1633 / -0.1454 / -0.1433 | -0.1507 | 0.0110 | 0.0200 [-0.1633, -0.1433] |
| 4 | chain_validity | 0.9649 / 0.9925 / 0.9855 | 0.9810 | 0.0143 | 0.0276 [0.9649, 0.9925] | +0.0156 / +0.0432 / +0.0362 | +0.0316 | 0.0143 | 0.0276 [+0.0156, +0.0432] |
| 4 | hop_count_exact_match | 0.5000 / 0.4550 / 0.4400 | 0.4650 | 0.0312 | 0.0600 [0.4400, 0.5000] | +0.1900 / +0.1450 / +0.1300 | +0.1550 | 0.0312 | 0.0600 [+0.1300, +0.1900] |
| 4 | under_decomposition | 0.4650 / 0.5200 / 0.5200 | 0.5017 | 0.0318 | 0.0550 [0.4650, 0.5200] | +0.0600 / +0.1150 / +0.1150 | +0.0967 | 0.0318 | 0.0550 [+0.0600, +0.1150] |
| 4 | over_decomposition | 0.0350 / 0.0250 / 0.0400 | 0.0333 | 0.0076 | 0.0150 [0.0250, 0.0400] | -0.2500 / -0.2600 / -0.2450 | -0.2517 | 0.0076 | 0.0150 [-0.2600, -0.2450] |

## Hardware controls and seed-vs-seed context (uncorrected)

`hardware_control` ("reproduced" only at 600/600 identical decomposition strings):

- **seed 42 retrained on the L4 vs stored exp-026 (3090): 215/600 identical — not reproduced.** Same seed, data,
  config and code, different GPU (and the L4 trained under GPU sharing). On the 7 terms × 4 strata the pair is
  significant uncorrected in 2/28 cells by the p-test (overall GED +0.0130, hop-3 SARI −0.0193) and 3/28 by the
  bootstrap CI (those two plus hop-4 chain validity +0.0201).
- **prompting re-run vs stored exp-015: 586/600 identical — not reproduced.** 0/28 cells significant by the p-test,
  1/28 by the bootstrap CI (overall chain validity +0.0036).

So the Colab seed 42 is a different adapter from exp-026, not a copy: the three-seed primary set carries no
hardware term, and exp-026 itself enters only the reference family and the secondary spread.

Seed-vs-seed pairs (p-test; the bootstrap CI gives the same count for each): seed 43 vs 42 4/28 (overall break EM
+0.0217, hop-2 SARI +0.0273, hop-2 GED −0.0264, hop-3 break EM +0.0300); seed 44 vs 42 0/28; seed 44 vs 43 1/28
(overall break EM −0.0233). Binary terms use exact McNemar, continuous terms the paired t-test; these pairs are
context and are not Holm-corrected.

## What the numbers are and are not

- Against prompting on the same GPU, every one of the three seeds reproduces the reference's Holm verdict in 26–28
  of 28 cells, and 17 of the reference's 18 Holm-significant cells hold in all three seeds. The overall gains in
  break EM, SARI, GED, hop-count EM and over-decomposition are Holm-significant for every seed, with seed-to-seed
  SD between 0.0019 (hop-count EM) and 0.0130 (break EM).
- Break EM is the term that moves most across seeds (overall 0.0817–0.1050; gain +0.0467 to +0.0700), and its
  hop-3 and hop-4 cells are not stable: hop-3 is Holm-significant only for seed 43, and hop-4 is not distinguishable
  from prompting for any seed or the reference.
- Under-decomposition is higher for the fine-tune in every seed overall (+0.0267 to +0.0317) but not significant in
  the reference or any seed.
- n = 3 seeds. The spread describes these three runs; it is not an estimate of a population variance.
- The run measures training-seed variance at one data set, one model and one decode seed. It says nothing about
  pool-composition or eval-sample variance (issue #56).
