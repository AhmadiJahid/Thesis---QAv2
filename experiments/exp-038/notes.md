# exp-038 — weight-space repair of under-decomposition at depth: run note

ADR 0042; design and stages in `README.md`; Claude's two choices in `choices.md` and `choice.json`.
Run on Colab (NVIDIA L4, `gpu.json`: 22.0 GiB) on 2026-12-09, headless, from branch `exp-038-run`
(created from `main` d4d4fd3). Every pinned-600 decomposer and evaluator snapshot records commit
`8cc115c560cb69cf60564e94707e42a0877ca395` on `exp-038-run` with `dirty: false` (the `git` block of each
`pinned600/*/eval/eval_metrics.json` and decomposer `config.json`). `environment.json` records the commits
per stage: start d4d4fd3 (twice: attempt 1 and attempt 2), after pause 1 86e0ce4, after pause 2 8cc115c;
torch 2.10.0+cu128, transformers 5.5.4, peft 0.20.0.

**Committed here** (copied unchanged from Drive `MyDrive/thesis-exp038/`, the mirror of `/content/exp038`;
the list is the notebook's final COPY_BACK cell): `environment.json`, `gpu.json`, `target.json`, `splits.json`,
`locate_{locate,val_select,val_confirm}.done.json`, `directions_summary.json`, `directions_table.md`,
`candidates.json`, `proposed_choice.json`, `equivalence.json`, `specs_frozen.json`, `arms.json`,
`sweep_val_select/manifest.json` + 24 `*.summary.json`, `confirm_val_confirm/*.summary.json` (5),
`specs/spec_*.json` (5), `analysis/analysis_config.json`, `analysis/analysis_metrics.json`, and per arm
`pinned600/<arm>.<sha12>/decomposer/<ts>/{config,metrics}.json` and `pinned600/<arm>.<sha12>/eval/eval_metrics.json`.
Every file's size equals its Drive size. The five `specs/spec_*.json` sha256 equal the values in
`specs_frozen.json`. `analysis_config.json` records `evaluator_sha256` `b3901a32…e6c9e`, equal to
`scripts/musique_decompositions_evaluator.py` at 8cc115c (checked locally). `refine_candidates.json` is not
on Drive: no refinement round ran (`proposed_choice.json` `length_match.refined_candidates_swept: 0`).
`analysis.py` was not re-run locally.

**Drive only (heavy or data-bearing, not copied):** `acts_*.npy` (`acts_locate.npy` alone is 897 MB),
`boundaries_*.jsonl`, `generations*.jsonl`, `specs/direction_{edit,random}.npy` (sha256 in `specs_frozen.json`),
every pinned-600 `results.json`, `eval_per_item.json` (sha256 in `analysis_config.json`), `eval_config.json`,
per-arm `notes.md`/`eval_notes.md` and per-prompt logs, `confirm_candidates.json` (not in COPY_BACK).
Run logs: `MyDrive/thesis-colab-runs/exp-038/{driver.log, executed.ipynb, locate_debug.log, pause1.go, pause2.go}`.

## Patches and attempts

The notebook was patched for a headless run (relayed by the lead; `driver.log` shows it ran
`/content/patched/exp-038.ipynb` on branch `exp-038-run`):

- Drive mount replaced by an assert that Drive is already mounted.
- `HF_TOKEN` read from the environment.
- `BRANCH='exp-038-run'` (the committed notebook clones `main`), `WORK='/content/work038'`.
- Both pause cells wait for a Drive flag (`MyDrive/thesis-colab-runs/exp-038/pause{1,2}.go`), then `git pull`.
  `pause1.go`: "released by Claude at 2026-12-09T07:45:06Z; expects exp-038-run at 86e0ce4".
  `pause2.go`: "released by Claude at 2026-12-09T12:46:22Z; expects exp-038-run at 8cc115c". The driver log
  shows the fast-forwards d4d4fd3..86e0ce4 and 86e0ce4..8cc115c.

**Attempt 1** (launch 07:10:46 UTC) stopped at `locate`: peft 0.20 raised
`ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0
are supported` while attaching the adapter (`locate_debug.log`). Fix: `pip uninstall torchao` (exp-038 does not
use it); no pinned package or cell changed. **Attempt 2** (launch 07:28:06 UTC) ran end to end; the executed
notebook was written to Drive after the analysis cell.

**Shared GPU.** `driver.log` line 2: "alongside exp-044 small-model steps"; `nvidia-smi` at attempt 2 shows an
exp-044 Python process holding 1,580 MiB. No peak-VRAM figure for exp-038 alone is recorded here.

## Steps and gates

| stage | record | result |
|---|---|---|
| split | `splits.json` | seed 42; 19,938 train rows, 2,000 adapter rows excluded; locate 1,200 / val_select 300 / val_confirm 300 (ids sha256 recorded); 16/16 leakage checks with overlap 0 (dev, pinned 600, adapter pool, earlier splits, dev question text) |
| target | `target.json` | Mistral-7B-Instruct-v0.3 + exp-026 adapter merged, base model asserted, 7,248,023,552 parameters, ceiling 1.5e10 asserted, lm_head/embed untied |
| locate | `locate_*.done.json` | locate 1,200 items, 3,423 boundaries (continue_needed 2,208, correct_stop 1,004, premature_stop 182, late 15/14), 549.5 s; val_select 300 items, 858 boundaries, 112.0 s; val_confirm 300 items, 75.6 s (no activations kept, by design); 0 items skipped |
| directions | `directions_table.md` | `stop_vs_continue` val AUROC 0.985 at L12, ≥ 0.996 from L15, 1.000 at L26–L31; `premature_vs_correct_stop` 0.490–0.611 at every layer (best 0.611 at L17); proposed layers 28/26/27 and 17/18/20 |
| pause 1 | 86e0ce4 | kept the proposal, added `orth_stop_vs_continue_L16_a{0.5,1.0}` (`choices.md`) |
| sweep | `sweep_val_select/` | 24 candidates on val_select, 17,966 s summed (`seconds` fields) |
| choose / pause 2 | `proposed_choice.json`, 8cc115c | default rule's pick `orth_stop_vs_continue_L27_a0.5`, length-matched control `eos_bias_-4` (val_select mean steps 2.903 vs 2.893, gap −0.010, tolerance 0.05); `choice.json` committed once |
| freeze | `specs_frozen.json` | 7 files hashed, choice commit 8cc115c, frozen 12:46:40 UTC |
| equivalence | `equivalence.json` | hook vs weight edit on 8 rows: max abs logit diff 0.0234 (threshold 0.5), all argmax equal, passed |
| confirm | `confirm_val_confirm/` | five arms once on val_confirm (table below) |
| pinned 600 × 5 | `pinned600/*/` | each arm 600/600 rows, 0 empty, 45/45 anchors, max_new_tokens 1024; rows at max_new_tokens 0 except eos_control 2; weight edit changed 0 (baseline), 2,550,136,832 (edit, random), 1 (eos_control), 4,096 (norm_control) parameters (`driver.log`, `analysis_metrics.json` `weight_change`) |
| analysis | `analysis/` | 6 Holm families of 28; headline rule evaluated; reproduction check |

The random direction's weight change is 0.941 of the edit's in Frobenius norm (`weight_change.random_over_edit_delta_fro`;
edit ‖Δ‖ 1.214, ratio to ‖W‖ 0.0084; random ‖Δ‖ 1.143, ratio 0.0079).

**Reproduction check** (`analysis_metrics.json` `reproduction_check`): the in-notebook baseline (merged fp16 on
the L4) has the same predicted step count as stored exp-026 (unmerged adapter on the 3090) on 590/600 items. Every
test below pairs against the in-notebook baseline, never exp-026's stored file. The in-notebook baseline's hop-4
hop-count EM / under / over (0.500 / 0.465 / 0.035) equal exp-026's (README).

## Sweep on val_select (300 train rows; `sweep_val_select/*.summary.json`)

| candidate | hop-count EM | under | over | mean steps | hop-2 EM | hop-4 EM | hop-4 under | rows at max_new_tokens | rule |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.810 | 0.160 | 0.030 | 2.86 | 0.97 | 0.67 | 0.31 | 0 | |
| orth_stop_vs_continue_L28_a0.5 | 0.827 | 0.140 | 0.033 | 3.08 | 0.97 | 0.69 | 0.28 | 1 | admissible |
| orth_stop_vs_continue_L28_a1.0 | 0.317 | 0.040 | 0.643 | 50.80 | 0.37 | 0.24 | 0.11 | 280 | rejected |
| orth_stop_vs_continue_L26_a0.5 | 0.790 | 0.110 | 0.100 | 6.62 | 0.88 | 0.69 | 0.23 | 29 | rejected |
| orth_stop_vs_continue_L26_a1.0 | 0.310 | 0.040 | 0.650 | 46.04 | 0.33 | 0.33 | 0.11 | 300 | rejected |
| **orth_stop_vs_continue_L27_a0.5** | **0.843** | 0.123 | 0.033 | 2.90 | 0.97 | 0.73 | 0.24 | 0 | **chosen** |
| orth_stop_vs_continue_L27_a1.0 | 0.367 | 0.037 | 0.597 | 47.18 | 0.44 | 0.29 | 0.09 | 273 | rejected |
| orth_stop_vs_continue_L16_a0.5 | 0.793 | 0.170 | 0.037 | 2.86 | 0.98 | 0.59 | 0.37 | 0 | admissible |
| orth_stop_vs_continue_L16_a1.0 | 0.477 | 0.093 | 0.430 | 35.55 | 0.56 | 0.36 | 0.19 | 120 | rejected |
| actadd_stop_vs_continue_L28 | 0.017 | 0.000 | 0.983 | 84.71 | 0.05 | 0.00 | 0.00 | 300 | diagnostic |
| orth_premature_vs_correct_stop_L17_a0.5 | 0.800 | 0.167 | 0.033 | 2.87 | 0.95 | 0.66 | 0.33 | 0 | admissible |
| orth_premature_vs_correct_stop_L17_a1.0 | 0.773 | 0.193 | 0.033 | 2.84 | 0.96 | 0.61 | 0.36 | 0 | admissible |
| orth_premature_vs_correct_stop_L18_a0.5 | 0.803 | 0.163 | 0.033 | 2.86 | 0.96 | 0.65 | 0.33 | 0 | admissible |
| orth_premature_vs_correct_stop_L18_a1.0 | 0.793 | 0.177 | 0.030 | 2.84 | 0.96 | 0.63 | 0.35 | 0 | admissible |
| orth_premature_vs_correct_stop_L20_a0.5 | 0.817 | 0.163 | 0.020 | 2.85 | 0.97 | 0.68 | 0.32 | 0 | admissible |
| orth_premature_vs_correct_stop_L20_a1.0 | 0.807 | 0.170 | 0.023 | 2.84 | 0.95 | 0.67 | 0.33 | 0 | admissible |
| actadd_premature_vs_correct_stop_L17 | 0.810 | 0.160 | 0.030 | 2.86 | 0.97 | 0.66 | 0.32 | 0 | diagnostic |
| eos_bias_-0.5 | 0.813 | 0.157 | 0.030 | 2.86 | 0.97 | 0.67 | 0.31 | 0 | control |
| eos_bias_-1 | 0.813 | 0.157 | 0.030 | 2.86 | 0.97 | 0.67 | 0.31 | 0 | control |
| eos_bias_-2 | 0.820 | 0.150 | 0.030 | 2.87 | 0.97 | 0.68 | 0.30 | 0 | control |
| eos_bias_-3 | 0.820 | 0.143 | 0.037 | 2.88 | 0.96 | 0.69 | 0.29 | 0 | control |
| **eos_bias_-4** | 0.823 | 0.137 | 0.040 | 2.89 | 0.95 | 0.70 | 0.28 | 0 | **length-matched control** |
| eos_bias_-6 | 0.787 | 0.137 | 0.077 | 5.65 | 0.90 | 0.68 | 0.28 | 10 | control |
| final_norm_x0.6 | 0.810 | 0.160 | 0.030 | 2.86 | 0.97 | 0.67 | 0.31 | 0 | sanity check |

Rejections are `proposed_choice.json` `rejected` (each: over-decomposition rise and 2-hop hop-count EM drop
above the limits 0.05 / 0.05).

## val_confirm (300 train rows, one run of the five frozen arms; `confirm_val_confirm/*.summary.json`)

| arm | hop-count EM | under | over | mean steps | hop-2 EM | hop-4 EM | hop-4 under | hop-4 over |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.823 | 0.163 | 0.013 | 2.83 | 1.00 | 0.66 | 0.33 | 0.01 |
| edit | 0.830 | 0.150 | 0.020 | 2.86 | 1.00 | 0.66 | 0.31 | 0.03 |
| eos_control | 0.830 | 0.143 | 0.027 | 2.87 | 0.98 | 0.68 | 0.30 | 0.02 |
| random | 0.827 | 0.160 | 0.013 | 2.83 | 1.00 | 0.67 | 0.32 | 0.01 |
| norm_control | 0.823 | 0.163 | 0.013 | 2.83 | 1.00 | 0.66 | 0.33 | 0.01 |

## Pinned 600 (ADR 0007, 200/hop; `pinned600/*/eval/eval_metrics.json`; mean steps from `analysis_metrics.json` `step_distributions`)

Overall:

| arm | hop-count EM | under | over | SARI | Break EM | GED | chain validity | mean steps |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.702 | 0.260 | 0.038 | 0.680 | 0.097 | 0.320 | 0.975 | 2.763 |
| edit | 0.705 | 0.238 | 0.057 | 0.682 | 0.100 | 0.323 | 0.981 | 2.830 |
| eos_control | 0.700 | 0.247 | 0.053 | 0.679 | 0.095 | 0.323 | 0.974 | 3.058 |
| random | 0.698 | 0.255 | 0.047 | 0.680 | 0.097 | 0.322 | 0.975 | 2.778 |
| norm_control | 0.702 | 0.260 | 0.038 | 0.680 | 0.097 | 0.320 | 0.975 | 2.763 |

Hop 2:

| arm | hop-count EM | under | over | SARI | Break EM | GED | chain validity | mean steps |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.965 | 0.015 | 0.020 | 0.735 | 0.220 | 0.206 | 0.985 | 2.010 |
| edit | 0.960 | 0.000 | 0.040 | 0.739 | 0.225 | 0.215 | 0.990 | 2.065 |
| eos_control | 0.965 | 0.000 | 0.035 | 0.735 | 0.215 | 0.210 | 0.990 | 2.540 |
| random | 0.965 | 0.010 | 0.025 | 0.731 | 0.220 | 0.211 | 0.985 | 2.020 |
| norm_control | 0.960 | 0.015 | 0.025 | 0.734 | 0.220 | 0.206 | 0.985 | 2.015 |

Hop 3:

| arm | hop-count EM | under | over | SARI | Break EM | GED | chain validity | mean steps |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.640 | 0.300 | 0.060 | 0.666 | 0.055 | 0.352 | 0.975 | 2.765 |
| edit | 0.640 | 0.280 | 0.080 | 0.665 | 0.055 | 0.351 | 0.988 | 2.845 |
| eos_control | 0.635 | 0.295 | 0.070 | 0.666 | 0.055 | 0.353 | 0.980 | 2.780 |
| random | 0.635 | 0.300 | 0.065 | 0.665 | 0.055 | 0.354 | 0.975 | 2.770 |
| norm_control | 0.640 | 0.300 | 0.060 | 0.667 | 0.055 | 0.350 | 0.975 | 2.765 |

Hop 4:

| arm | hop-count EM | under | over | SARI | Break EM | GED | chain validity | mean steps |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.500 | 0.465 | 0.035 | 0.638 | 0.015 | 0.403 | 0.965 | 3.515 |
| edit | 0.515 | 0.435 | 0.050 | 0.642 | 0.020 | 0.403 | 0.966 | 3.580 |
| eos_control | 0.500 | 0.445 | 0.055 | 0.637 | 0.015 | 0.405 | 0.953 | 3.855 |
| random | 0.495 | 0.455 | 0.050 | 0.644 | 0.015 | 0.401 | 0.964 | 3.545 |
| norm_control | 0.505 | 0.465 | 0.030 | 0.638 | 0.015 | 0.402 | 0.965 | 3.510 |

**Length.** `length_gap_pinned600_eos_control_minus_edit_mean_steps`: overall +0.228, hop 2 +0.475, hop 3 −0.065,
hop 4 +0.275. The eos_control histogram has two run-on items, one at 64 steps (gold hop 4) and one at 103 steps
(gold hop 2); eos_control is also the only arm with rows at max_new_tokens (2). Without those two items its overall mean is 2.789
(computed from the histogram: (1,835 − 167) / 598), against the edit's 2.830. So the length match made on
val_select (gap −0.010) roughly holds on the pinned 600 apart from the two run-ons.

**Norm-only sanity check.** Not bit-identical to the baseline on the pinned 600: 2 items change hop-count
match (one at hop 2, one at hop 4; McNemar discordant pairs in `pairs.C_norm_control_vs_baseline`), the
step histogram moves by one item at 2/3/4/5 steps, and SARI/GED move by at most 0.0017 (hop-3 GED). ADR 0042 expected "the baseline up to fp16 rounding"; this is consistent with that, not a proof of it. On val_select
and val_confirm it matched the baseline on every reported number.

## Holm families (`analysis_metrics.json` `holm_families`, `pairs`)

One family per pair: 7 report-card terms × 4 strata (overall, hop 2/3/4) = 28 tests; exact McNemar for binary
terms, paired t for continuous; seed 42, 10,000 bootstrap iterations, α 0.05. Families are not pooled.

| family | Holm-significant | uncorrected p < 0.05 | hop-4 under: diff, p, Holm p |
|---|---|---|---|
| P edit vs baseline | 0/28 | 2 (overall under p 0.035, Holm 0.947; overall over p 0.013, Holm 0.356) | −0.030, 0.286 (22 discordant: 8 vs 14), 1.0 |
| L edit vs eos_control | 0/28 | 0 (smallest p 0.080, overall chain validity) | −0.010, 0.832 (22 discordant: 10 vs 12), 1.0 |
| R edit vs random | 0/28 | 0 (smallest p 0.110, overall under) | −0.020, 0.524 (22 discordant: 9 vs 13), 1.0 |
| C eos_control vs baseline | 0/28 | 3 (overall under p 0.008, Holm 0.211; overall over p 0.004, Holm 0.109; hop-4 chain validity p 0.035, Holm 0.917) | −0.020, 0.125 (0 vs 4), 1.0 |
| C random vs baseline | 0/28 | 2 (hop-2 GED p 0.048; hop-4 SARI p 0.031, Holm 0.872) | −0.010, 0.5 (0 vs 2), 1.0 |
| C norm_control vs baseline | 0/28 | 0 | 0.000, 1.0 (0 discordant), 1.0 |

**Headline** (`headline`): rule "hop-4 under_decomposition lower for the edit and Holm-significant in BOTH
family P and family L". P: difference −0.03, Holm p 1.0, not significant. L: difference −0.01, Holm p 1.0, not
significant. **`claim_supported: false`.**

## Reading

- **The direction is findable.** A stop-vs-continue direction separates step boundaries almost perfectly on
  held-out train rows (val AUROC 1.000 at L26–L31). A direction that tells a premature stop from a correct one
  barely exists in the residual stream (val AUROC ≤ 0.611), and editing it moved nothing beyond noise on val_select.
- **Removing it does no better than the controls.** On the pinned 600 the chosen edit moves hop-4
  under-decomposition from 0.465 to 0.435, and a single-parameter EOS-logit bias of −4 moves it to 0.445; a
  random direction of 0.94× the edit's weight-change norm gives 0.455. None of the edit's differences, against
  the baseline, the length-matched control or the random direction, survives Holm in any of 28 cells, and the
  edit-vs-control hop-4 difference is 2 items of 200. What the edit does on the pinned 600 is close to what
  making the model a little less willing to stop does: under-decomposition down, over-decomposition up by
  about the same amount, hop-count EM flat.
- **The val_select margin did not hold.** Chosen edit vs eos_bias_-4 vs baseline, hop-count EM: val_select
  0.843 / 0.823 / 0.810 (the split it was chosen on), val_confirm 0.830 / 0.830 / 0.823, pinned 600
  0.705 / 0.700 / 0.702. The 6-of-300 margin recorded as a caveat before the test (`choices.md`, pause 2) was
  selection on the split the choice was made on. This is a null result under ADR 0042's pre-registered rule.
- α = 1.0 on any stop direction, and steering at L28, break stopping outright (mean 35–85 steps, 120–300 of 300
  rows at max_new_tokens on val_select): the direction does control stopping, but only as a blunt length knob.

## Timing (Drive file times and `seconds` fields, UTC 2026-12-09)

Attempt 2 launched 07:28:06; locate done 07:37–07:41; directions 07:41; pause 1 released 07:45:06; sweep
07:47–12:45 (17,966 s summed); pause 2 released 12:46:22; freeze 12:46:40; confirm and equivalence to 12:57;
pinned-600 decodes started 12:57:52, 13:26:48, 13:46:16, 14:07:18, 14:26:05 (run ids); per-arm generation
seconds 1,705 (baseline), 1,138 (edit), 1,231 (eos_control), 1,097 (random), 1,097 (norm_control)
(decomposer `metrics.json` `cost`); analysis files written 14:44.
