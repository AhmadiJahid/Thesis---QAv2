# exp-040 — query masking on the v2 pipeline, 50/hop subset: run note

ADR 0046 (amended: 150-id subset, 50/hop). Design and pre-declared Holm families in `config.json`. Run on
Colab (NVIDIA L4, 23,034 MiB, driver 580.82.07, compute capability 8.9) on 2026-12-09 from commit
`2baa34c6745128754e0c035d7301d52d839af9ad` (Drive `MyDrive/thesis-exp-040-subset150/launch_sha.txt`).
The notebook checked out that commit detached through the EXP040_COMMIT / EXP040_BRANCH environment
variables, and every step logs `git 2baa34c… (clean)`. The executed notebook's cells are identical to the
committed `notebooks/exp-040_masking_v2_colab.ipynb`, so the run was not patched, and no cell errored.
Seed 42, Mistral-7B-Instruct-v0.3, 4-bit NF4, unguided.

**Committed here:** `compare_metrics.json`, copied unchanged from Drive
`MyDrive/thesis-exp-040-subset150/compare_metrics.json` (sha256 `a4992a4c…6985`). It was written on Colab by
`compare.py` (`run.sh compare`, rc=0) at the run commit. It records `config_sha256` `95c22e96…2e96`, the
evaluator sha256 `b3901a32…6c9e` and the subset manifest sha256 `94d4e6e0…8d4c`, and all three equal the
committed files at 2baa34c. Also committed: `retrieval_check.json` (Drive
`runs/exp-040/retrieval/check.json`) and `run_configs/<arm>.json`, the four full-arm decomposer snapshots.
Heavy outputs stay on Drive under `MyDrive/thesis-exp-040-subset150/runs/exp-040/`. The per-item eval files
were not copied, so `compare.py` was not re-run on the laptop.

Earlier launches: a first T4 launch at 23:41 UTC on 2026-12-08, under the 600-question design, failed at
the retrieval step (rc=2). A second launch at 23:53 was stopped within a minute during setup. Both wrote
only to the separate folder `MyDrive/thesis-exp-040`, which is not read here (`thesis-colab-runs/session.md`,
`exp-040/driver.log`).

## Completion (Drive `colab_steps.jsonl`)

| step | rc | wall s | sampled peak MiB (whole GPU) | run dir |
|---|---|---|---|---|
| retrieval (rebuild + check) | 0 | 550 | 8,070 | `retrieval/` |
| canary typed_rerun | 0 | 219 | 12,690 | `canary/typed_rerun/decomposer/20261209_003059` |
| typed_rerun | 0 | 1,120 | 12,818 | `typed_rerun/decomposer/20261209_003438` |
| canary raw | 0 | 67 | 9,370 | `canary/raw/decomposer/20261209_005319` |
| raw | 0 | 891 | 9,490 | `raw/decomposer/20261209_005425` |
| canary uniform | 0 | 72 | 9,372 | `canary/uniform/decomposer/20261209_010916` |
| uniform | 0 | 1,045 | 9,524 | `uniform/decomposer/20261209_011028` |
| canary typed_rebuilt | 0 | 146 | 9,422 | `canary/typed_rebuilt/decomposer/20261209_012753` |
| typed_rebuilt | 0 | 1,115 | 9,534 | `typed_rebuilt/decomposer/20261209_013019` |
| compare | 0 | 2 | — | `compare_metrics.json` |

exp-039 shared the L4 for the whole run, so the peak-VRAM column (whole GPU) is not exp-040's own
footprint.

**Retrieval** (`retrieval_check.json`): the rebuilt artifact has 600 rows and 600 distinct ids (200/200/200),
sha256 `e822e773…8cf17`, pinned, with no errors. Typed exemplars equal exp-014's (ordered top-5) for 555/600
queries, and for **136/150** on the evaluation subset. The 14 differing subset ids are listed in the file. Under
the rule set in advance, typed_rebuilt therefore ran and is the typed side of the primary pairs
(`compare_metrics.json` → `typed_comparator.system = typed_rebuilt`). Subsets: typed_rerun read
`exp014_typed_subset150.jsonl` (sha256 `15386875…1490`); raw, uniform and typed_rebuilt read
`allmodes_subset150.jsonl` (sha256 `1808857d…2c`). Each has 150 rows (50/50/50) and was re-verified before
every decode.

**Health gates** (per-arm `health.json`; all `ok: true`): every canary had 20/20 rows and 0 empty, with rows
at max_new_tokens of 1 / 0 / 0 / 1 (typed_rerun / raw / uniform / typed_rebuilt), limit 1. Every full arm had
150/150 rows and 0 empty (limit 1), with rows at max_new_tokens of 7 / 4 / 5 / 7, limit 7. Every arm
evaluated 150 rows (`compare_metrics.json` → `inputs.*.n_items`), and every pair has identical ids
(n = 150).

## Report card per arm (`compare_metrics.json` → `inputs.*.report_card_means`, n = 150)

| arm | break EM | SARI | GED ↓ | chain validity | hop EM | under ↓ | over ↓ |
|---|---|---|---|---|---|---|---|
| typed_rebuilt (primary typed) | 0.0267 | 0.5870 | 0.4580 | 0.9673 | 0.5533 | 0.1867 | 0.2600 |
| typed_rerun (exp-014 typed) | 0.0267 | 0.5864 | 0.4558 | 0.9673 | 0.5533 | 0.1867 | 0.2600 |
| uniform | 0.0333 | 0.5656 | 0.4985 | 0.9789 | 0.4333 | 0.2267 | 0.3400 |
| raw | 0.0267 | 0.5698 | 0.4891 | 0.9673 | 0.4400 | 0.2000 | 0.3600 |
| exp-020 stored (these 150 ids) | 0.0267 | 0.5811 | 0.4597 | 0.9764 | 0.5600 | 0.1800 | 0.2600 |

## F1: primary pairs, overall, 14 tests: 0 significant after Holm (4 uncorrected)

| pair | term | difference (typed minus other) | test p | Holm p |
|---|---|---|---|---|
| typed − uniform | GED | −0.0405, CI [−0.0731, −0.0083] | 0.0146 (paired t) | 0.204 |
| typed − uniform | hop-count EM | +0.1200 (35 vs 17 discordant) | 0.0175 (McNemar) | 0.228 |
| typed − raw | hop-count EM | +0.1133 (40 vs 23) | 0.0430 | 0.473 |
| typed − raw | over-decomposition | −0.1000 (15 vs 30) | 0.0357 | 0.428 |

All four point toward typed. None survives Holm (smallest Holm p in F1 is 0.204). Under ADR 0036 item 4 that
reads as "not distinguishable" at this power, never "equal". The power estimate made before the run
(`power_estimate.json`) put the overall 80%-power minimum detectable difference at about 10-18 points on
hop-count EM / under / over.

## F2: primary pairs, per hop, 42 tests: 0 significant after Holm (4 uncorrected)

| pair | hop | term | difference | test p | Holm p |
|---|---|---|---|---|---|
| typed − uniform | 2 | GED | −0.0644, CI [−0.1183, −0.0142] | 0.0200 | 0.781 |
| typed − uniform | 2 | hop-count EM | +0.2000 (12 vs 2) | 0.0129 | 0.531 |
| typed − uniform | 2 | over-decomposition | −0.2000 (2 vs 12) | 0.0129 | 0.531 |
| typed − uniform | 4 | SARI | +0.0500, CI [+0.0222, +0.0795] | 0.0014 | 0.059 |

Smallest Holm p in F2: 0.059 (typed − uniform SARI at hop 4).

## Pairs outside the families (uncorrected; overall)

- **uniform − raw**: 0 of 7 terms significant (smallest p 0.49, chain validity).
- **Hardware control (typed_rerun vs stored exp-020, exp-032 re-parse, on these 150 ids):** 121/150
  decompositions are identical as exact strings, against a rule of 150/150, so the result is **not reproduced**
  (`hardware_control`). The scored effect is small: 0 of 7 terms differ (largest |diff| 0.0091, chain validity,
  p 0.28). Comparisons against stored exp-020 numbers are therefore hardware-confounded. The primary pairs
  were all decoded on the same L4 in one session, so they are unaffected.
- **typed_rebuilt − typed_rerun** (effect of the 14 rebuilt typed exemplar lists): 0 of 7 terms differ
  (|diff| ≤ 0.0022).

## Scope

Every number here is on the 150-id subset (50/hop) of the ADR 0007 pinned 600. It is not comparable to a
pinned-600 number except on these ids.
