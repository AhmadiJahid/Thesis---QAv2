# exp-036 — Qwen3.5-9B pool-only fine-tune: run note

Refs #49, #50. Design: ADR 0044, `README.md`, `run_config.json`. Run on Colab (NVIDIA L4, 23,034 MiB)
on 2026-11-27 from commit `158f4846dd97617c2c91b5d11b465d1bf38ef573` (Drive `pinned_commit.txt`;
every snapshot records it with a clean tree). Seed 42.

**Committed here:** `config.json`, `metrics.json` and `environment.json` (copied unchanged from Drive
`MyDrive/thesis-exp-036/experiments_exp-036/`, written by the notebook), and `compare_metrics.json`
(written on the laptop by `compare.py`, below). Heavy outputs stay outside git: on Drive under
`MyDrive/thesis-exp-036/runs/exp-036/`, and the laptop copy under the ignored `runs/exp-036/`
(train / decomposer snapshots, both evals, the three `--compare` dirs, and `colab_logs/`).

**How the outputs were brought back.** `exp-036_copyback.zip` (50,647,574 bytes) is over the Drive
connector's 10 MB download limit, so the files the README lists were downloaded one by one from the same
Drive folders instead. The adapter weights were not downloaded (see "Adapter" below).

## Completion and gates (all from the run's own files)

| step | evidence | result |
|---|---|---|
| train | `logs/train.log` ends `### rc=0`; `metrics.json` → `training_metrics` | 250 steps, train_loss 0.4356, 8,882.8 s, peak 13.782 GiB (`max_memory_allocated`); 2,000 examples (1461/413/126), pool sha256 `cc364662…6646`, eval overlap 0; trainable 29,097,984 of 8,982,901,248 (matches the pre-run derived figure) |
| 4-bit eval (PRIMARY) | `logs/evaluator_4bit.log` `### rc=0`; notebook gate dict all true | 600 rows (200/200/200), 0 empty, 0 degenerate, 1 at max_new_tokens; adapter prompt parity 0 mismatches; 45/45 anchors; 600 evaluated, 0 missing gold |
| fp16 eval (secondary) | `logs/evaluator_fp16.log` `### rc=0`; gate dict all true | 600 rows, 0 empty (gate ≤ 1), 0 degenerate (gate 0), 1 at max_new_tokens → **fp16 gate passed**, so `compare.py` ran without `--fp16-failed-gate` |

Generation time (`cost.total_generation_seconds`): 4-bit 2,828.0 s, fp16 1,887.9 s. Mean tokens per
query: 122.4 prompt + 29.8 (4-bit) / 30.3 (fp16) completion.

VRAM: `metrics.json` → `peak_nvidia_smi_memory_used_mib` reads 17,562 MiB for all three CSVs, while the
notebook printed 15,712 (train), 8,058 (4-bit eval) and 0 (fp16 eval). The two disagree, so neither is
reported as a measurement here; the `max_memory_allocated` training peak above is the one VRAM number used.

**Run incident (from `colab-runs/status.md`, no effect on outputs):** at ~05:55 UTC the runner launched a
second copy of the notebook by mistake. It was killed within ~2 min, before it reached training. Only one
`train_lora.py` ran, and the training snapshot is clean at the pinned commit. The `[ColabKernelApp] Parent
appears to have exited` line in `driver.log` comes from the killed copy.

## Results (`compare_metrics.json`; n = 600, same ids on every side)

Comparator per-item files are exp-032's re-parsed re-evaluations (`runs/exp-032/exp-0{15,26,27}/eval/`).
`compare.py` was run twice; the outputs were identical apart from the input-path strings. Evaluator,
`compare.py` and exp-029's machinery are unchanged between 158f484 and the compute HEAD 6b9384c
(`git diff --stat 158f484 6b9384c -- scripts/ src/ experiments/exp-036` touches only the new
`scripts/break_hg_rescore.py`).

Report-card means (`compare_metrics.json` → `inputs`):

| system | break EM | SARI | GED ↓ | chain validity | hop EM | under ↓ | over ↓ |
|---|---|---|---|---|---|---|---|
| exp-036 4-bit | 0.0850 | 0.6866 | 0.3060 | 0.9892 | 0.7350 | 0.2217 | 0.0433 |
| exp-036 fp16 | 0.0983 | 0.6982 | 0.2935 | 0.9930 | 0.7500 | 0.1900 | 0.0600 |
| exp-027 (Qwen prompting, 4-bit) | 0.0550 | 0.5984 | 0.4838 | 0.8471 | 0.5700 | 0.1350 | 0.2950 |
| exp-026 (Mistral pool FT, fp16) | 0.0967 | 0.6804 | 0.3191 | 0.9750 | 0.7033 | 0.2583 | 0.0383 |
| exp-015 (Mistral prompting, fp16) | 0.0350 | 0.5785 | 0.4699 | 0.9694 | 0.5433 | 0.2333 | 0.2233 |

### F1: pair (b), PRIMARY — exp-036 4-bit minus exp-027: 7 of 7 significant after Holm

| term | difference | test | Holm-adjusted p | favours |
|---|---|---|---|---|
| break EM | +0.0300 | McNemar | 0.00956 | fine-tune |
| SARI | +0.0882, CI [+0.0740, +0.1022] | bootstrap (p from paired t) | 4.65e-30 | fine-tune |
| GED | −0.1778, CI [−0.1984, −0.1572] | bootstrap | 3.06e-50 | fine-tune |
| chain validity | +0.1420, CI [+0.1134, +0.1711] | bootstrap | 6.71e-20 | fine-tune |
| hop-count EM | +0.1650 | McNemar | 1.85e-11 | fine-tune |
| under-decomposition | +0.0867 | McNemar | 1.13e-06 | **prompting** |
| over-decomposition | −0.2517 | McNemar | 3.16e-34 | fine-tune |

Six of seven terms favour the Qwen fine-tune. Under-decomposition goes the other way: the fine-tune
under-decomposes more (0.2217 vs 0.1350) while over-decomposing far less (0.0433 vs 0.2950).

### F2: pair (b) per gold hop: 17 of 21 significant after Holm (19 uncorrected)

The under-decomposition increase is concentrated at depth. Under-decomposition rates
(`eval_metrics.json` → `per_gold_hop_metrics`), exp-036 4-bit vs exp-027: hop 2 0.000 vs 0.025
(Holm p 0.13), hop 3 0.245 vs 0.130 (Holm p 0.00424, favours prompting), hop 4 0.420 vs 0.250 (Holm p
0.000109, favours prompting). Break EM per hop is not significant after Holm at any hop (hop 2 +0.055,
p_adj 0.13; hop 3 +0.040, p_adj 0.0859; hop 4 −0.005, p_adj 1). Every other per-hop cell (SARI, GED,
chain validity, hop EM, over) favours the fine-tune after Holm.

### F3: cross-family difference of differences: 4 of 7 significant after Holm

Per item, (exp-036 4-bit − exp-027) − (exp-026 − exp-015). Positive means the Qwen gain is larger in the
metric's raw units (for GED, under and over, lower is better).

| term | Qwen gain | Mistral gain | DoD, 95% CI | Holm p |
|---|---|---|---|---|
| break EM | +0.0300 | +0.0617 | −0.0317 [−0.0534, −0.0100] | 0.0274 * (Mistral gain larger) |
| SARI | +0.0882 | +0.1018 | −0.0137 [−0.0301, +0.0025] | 0.206 |
| GED | −0.1778 | −0.1508 | −0.0270 [−0.0498, −0.0042] | 0.0647 |
| chain validity | +0.1420 | +0.0056 | +0.1364 [+0.1036, +0.1707] | 7.55e-14 * (Qwen gain larger) |
| hop-count EM | +0.1650 | +0.1600 | +0.0050 [−0.0500, +0.0617] | 0.861 |
| under-decomposition | +0.0867 | +0.0250 | +0.0617 [+0.0167, +0.1067] | 0.0274 * (Qwen fine-tune adds more under-decomposition) |
| over-decomposition | −0.2517 | −0.1850 | −0.0667 [−0.1100, −0.0217] | 0.024 * (Qwen gain larger) |

Precision asymmetry (README): the Qwen gain is 4-bit vs 4-bit; the Mistral gain is fp16 vs fp16. The
chain-validity DoD also reflects the starting points: exp-027 prompting scores 0.8471 on chain validity,
exp-015 already 0.9694. That is a reading of the two baselines, not a test.

### F4: pair (a), secondary — exp-036 fp16 minus exp-026: 5 of 28 significant after Holm (12 uncorrected)

Overall: GED −0.0256 (p_adj 0.00622), chain validity +0.0180 (p_adj 0.0203) and under-decomposition
−0.0683 (0.1900 vs 0.2583, p_adj 0.000117) favour the Qwen fine-tune; break EM, SARI (p_adj 0.0565),
hop EM (p_adj 0.139) and over (p_adj 0.596) are not distinguishable after Holm. Per hop, the two
significant cells are at hop 4: GED −0.0585 (p_adj 0.000648) and under-decomposition −0.1350 (0.330 vs
0.465, p_adj 0.00671). This pair moves family, generation, size (8.95B vs 7.25B) and LoRA coverage
together (README "Framing"); it is not a one-factor family effect.

### Context only (in no family)

- exp-036 fp16 minus exp-027: same direction as pair (b) on all 7 terms, including under +0.0550 (favours prompting).
- exp-036 fp16 minus exp-036 4-bit (precision on the same adapter): SARI +0.0117, GED −0.0125 and under
  −0.0317 differ uncorrected; break EM, chain validity, hop EM and over do not.

## What this says, within the binding framing

- **Primary (pair b):** on Qwen3.5-9B, the pool-only fine-tune beats prompting at matched 4-bit precision
  on 6 of 7 report-card terms after Holm. It is worse on under-decomposition, and that cost sits at hops
  3 and 4.
- **Cross-family (F3 only):** the hop-count-EM and SARI gains are not distinguishable between families.
  The break-EM gain is smaller on Qwen. The chain-validity and over-decomposition gains are larger on Qwen.
  The fine-tune's added under-decomposition is larger on Qwen. "Not distinguishable" is not "equal"
  (ADR 0036).
- exp-026's finding that the pool fine-tune under-decomposes at depth also holds for Qwen (hop-4 under
  0.420 at 4-bit, 0.330 at fp16, vs exp-026's 0.465).

## Adapter (needed by exp-039 `qwen_ft`)

Drive: `MyDrive/thesis-exp-036/runs/exp-036/train/20261127_053354/adapter/` holds `adapter_model.safetensors`
(58,230,048 bytes, Drive id `1VtuLV5tvvEPTqwJzkOg5JaEXLsAUmOx2`, last modified 08:02:20 UTC), `adapter_config.json`
and `training_provenance.json`; the trainer's `checkpoint-125/` and `checkpoint-250/` (each with its own 58,230,048-byte
`adapter_model.safetensors`) are in a sibling folder of the same run. `runs/exp-036`
was a symlink to Drive during the run (notebook cell "runs/exp-036 in the clone is a symlink to Drive"),
so both evals loaded this file. Both passed adapter prompt parity and the base-model assertion and gave
healthy output (600/600, 0 empty, 0 degenerate). No sha256 of the weights file is recorded anywhere in
the run's outputs, and the file was not downloaded here (over the connector's 10 MB limit), so it has
not been hashed. The size matches 29,097,984 trainable parameters in 16-bit (58,195,968 bytes) plus a
safetensors header. That is a consistency check, not a hash.
