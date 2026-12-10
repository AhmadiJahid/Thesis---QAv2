# exp-037 — count-first decomposition arm: run note

ADR 0043; design and pre-declared families in `config.json` and `README.md`. Run on Colab (NVIDIA L4,
23,034 MiB, driver 580.82.07) on 2026-11-27 from commit `158f4846dd97617c2c91b5d11b465d1bf38ef573`
(Drive `MyDrive/thesis-exp-037/launch_sha.txt`; every decomposer and eval snapshot records it, clean
tree). Seed 42, 4-bit NF4, pinned 600.

**Committed here:** `metrics.json`, copied unchanged from Drive `MyDrive/thesis-exp-037/metrics.json`. It
was written on Colab by `build_metrics.py` (`run.sh metrics`, rc=0) at the run commit, and
`build_metrics.py` is unchanged between 158f484 and 6b9384c. Also committed: the four per-arm decomposer
snapshots, `run_configs/<arm>.json` (from `runs/exp-037/<arm>/decomposer/<ts>/config.json`). Heavy outputs
stay on Drive under `MyDrive/thesis-exp-037/runs/exp-037/`. The laptop's ignored `runs/exp-037/` holds only
the decomposer snapshots (config / metrics / notes), `colab_steps.jsonl` and `colab_logs/`; the per-row
results, eval and compare files were not copied, so `build_metrics.py` was not re-run locally.

## Completion (Drive `runs/exp-037/colab_steps.jsonl`, `driver.log`, `logs/*.log`)

| step | rc | wall s | sampled peak MiB | run dir |
|---|---|---|---|---|
| mistral_count_first (attempt 1) | **1** | 19 | 3 | — |
| mistral_count_first (attempt 2) | 0 | 5,202 | 4,740 | `decomposer/20261127_122659` |
| mistral_unguided_rerun | 0 | 4,285 | 4,746 | `decomposer/20261127_135341` |
| qwen_count_first | 0 | 3,215 | 8,050 | `decomposer/20261127_150506` |
| qwen_unguided_rerun | 0 | 3,197 | 7,952 | `decomposer/20261127_155841` |
| compare (6 pairs) | 0 | 24 | — | `compare/` |
| metrics | 0 | 2 | — | `metrics.json` |

Attempt 1 failed before decoding: `failed to load model mistralai/Mistral-7B-Instruct-v0.3: Could not
import module 'MistralForCausalLM'` (`driver.log`). According to `colab-runs/status.md`, the runner then
installed torchvision 0.25.0+cu128 and torchaudio 2.10.0+cu128 in the Colab environment and relaunched
once. That change was made to the environment, not to the repo: the code commit is the same. Attempt 2
resumed cleanly (`setup ... skipped_existing: 138`), and all four arms then ran in that one environment,
so the primary pairs are unaffected.

Every arm: 600 rows loaded (200/200/200), ids checked against the pinned files, retrieval sha256
`3f95c7dc…fdb0`, 45/45 anchors, `Evaluated 600 rows`, 0 missing gold. Health counts (`metrics.json` →
`arms`): empty decompositions 0 / 0 / 0 / **1** (qwen_unguided_rerun); rows at max_new_tokens
34 / 26 / 0 / 2 (mistral_cf / mistral_rerun / qwen_cf / qwen_rerun). The run notes print `k=3` for the
few-shot block while the loader line reads `k=5`; that is the known reporting bug, issue #53.

**Count line parsing** (`count_first.status_counts`): Mistral 599 ok, 1 malformed; Qwen 597 ok, 3 absent.
Rows without a count are kept and scored.

## Hardware control: neither re-run reproduced its stored baseline

Identical `decomposition` strings vs the stored re-parsed baseline: Mistral re-run vs exp-020 **484/600**;
Qwen re-run vs exp-027 **513/600**. The rule is 600/600, so neither model is "reproduced", and both
secondary pairs (count-first vs stored exp-020 / exp-027) are labelled hardware-confounded. The scored
effect of that drift is small: re-run minus stored is non-significant on all 8 terms for both models
(largest |diff| 0.01, `secondary_uncorrected.*_rerun_vs_exp0*`). The primary pairs use the same-machine
re-runs, so they are unaffected.

## Report card per arm (`metrics.json` → `arms.*.report_card`, n = 600)

| arm | break EM | SARI | GED ↓ | chain validity | hop EM | under ↓ | over ↓ | step F1 |
|---|---|---|---|---|---|---|---|---|
| mistral_count_first | 0.0383 | 0.5754 | 0.4714 | 0.9553 | 0.5283 | 0.1833 | 0.2883 | 0.1803 |
| mistral_unguided_rerun | 0.0400 | 0.5776 | 0.4824 | 0.9624 | 0.5183 | 0.1833 | 0.2983 | 0.1822 |
| qwen_count_first | 0.0433 | 0.5901 | 0.4430 | 0.8903 | 0.6817 | 0.2100 | 0.1083 | 0.2055 |
| qwen_unguided_rerun | 0.0567 | 0.6006 | 0.4801 | 0.8521 | 0.5750 | 0.1300 | 0.2950 | 0.2133 |

Cost per query (prompt + completion tokens, latency): Mistral count-first 446.2 + 103.7, 8.55 s vs re-run
395.2 + 81.6, 7.09 s; Qwen count-first 420.0 + 37.3, 5.16 s vs re-run 375.0 + 38.5, 5.27 s.

## F1: primary pairs, overall, 16 tests: 4 significant after Holm (6 uncorrected)

**Mistral (count-first minus re-run): 0 of 8 significant, uncorrected or Holm.** Largest differences: GED
−0.0111 (p 0.115), hop EM +0.0100 (McNemar 87/81, p 0.70), over −0.0100 (p 0.66); under +0.0000 (44/44
discordant).

**Qwen (count-first minus re-run):**

| term | difference | test p | Holm p | favours |
|---|---|---|---|---|
| hop-count EM | +0.1067 (133 vs 69 discordant) | 7.9e-06 | 0.000111 | count-first |
| under-decomposition | +0.0800 (69 vs 21) | 3.9e-07 | 5.8e-06 | **re-run** |
| over-decomposition | −0.1867 (19 vs 131) | 9.1e-22 | 1.4e-20 | count-first |
| GED | −0.0371, CI [−0.0540, −0.0200] | 2.2e-05 | 0.000291 | count-first |
| chain validity | +0.0382, CI [+0.0083, +0.0680] | 0.0136 | 0.163 | n.s. after Holm |
| SARI | −0.0105, CI [−0.0197, −0.0011] | 0.0261 | 0.287 | n.s. after Holm |
| break EM | −0.0133 (4 vs 12) | 0.0768 | 0.768 | n.s. |
| step F1 | −0.0078 | 0.216 | 1.0 | n.s. |

## F2: primary pairs × {hop EM, under} × gold hop, 12 tests: 3 significant after Holm (5 uncorrected)

| model | hop | hop EM cf vs rerun (Holm p) | under cf vs rerun (Holm p) |
|---|---|---|---|
| Mistral | 2 | 0.720 vs 0.770 (0.875) | 0.010 vs 0.000 (1.0) |
| Mistral | 3 | 0.520 vs 0.475 (1.0) | 0.200 vs 0.245 (0.875) |
| Mistral | 4 | 0.345 vs 0.310 (1.0) | 0.340 vs 0.305 (1.0) |
| Qwen | 2 | 0.900 vs 0.810 (**0.021**) | 0.000 vs 0.020 (0.875) |
| Qwen | 3 | 0.635 vs 0.505 (0.0724) | 0.230 vs 0.130 (**0.0182**, worse) |
| Qwen | 4 | 0.510 vs 0.410 (0.264) | 0.400 vs 0.240 (**<0.001**, worse) |

## Self-predicted count vs gold (`arms.*.count_first`)

| model | count = gold, all rows | hop 2 | hop 3 | hop 4 | mean signed error (parsed rows) | count = steps emitted (parsed rows) |
|---|---|---|---|---|---|---|
| Mistral | 0.5567 | 0.760 | 0.640 | 0.270 | −0.280 | 0.6144 |
| Qwen | 0.6283 | 0.835 | 0.640 | 0.410 | −0.169 | 0.8442 |

Both models predict too few hops at depth (Mistral below gold on 202 rows, above on 63; Qwen 156 / 64).
Mistral's emitted step count matches its own stated count on 61% of parsed rows; Qwen's on 84%.

## What this says (no direction was asserted in advance)

- **Mistral:** stating a count first changes nothing measurable. 0 of 8 overall and 0 of 6 per-hop tests
  are significant: "not distinguishable", not "equal" (ADR 0036).
- **Qwen:** count-first trades over-decomposition for under-decomposition. Hop EM rises (+0.107) and
  over-decomposition falls (−0.187), but under-decomposition rises (+0.080). At 4 hops, the case the arm
  was aimed at, under-decomposition is 0.400 vs 0.240, **worse** after Holm. So on these data the arm
  does not fix under-decomposition at 4 hops for either model: Mistral shows no change, and Qwen gets
  worse there.
- The self-predicted count is itself biased low at depth (hop-4 accuracy 0.27 / 0.41), which matches the
  under-decomposition result.
- The secondary pairs against stored exp-020 / exp-027 point the same way for Qwen (hop EM +0.1117, under
  +0.075, over −0.1867, all p < 0.001, uncorrected) but are hardware-confounded by the control above.
