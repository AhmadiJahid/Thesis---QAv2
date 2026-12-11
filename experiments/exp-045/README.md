# exp-045 — MetaQA 1-hop fix: single-lookup prompt variant + frozen entity normaliser

ADR [0051](../../docs/adr/0051-exp-045-metaqa-1hop-prompt-variant-and-entity-normaliser.md). Post-hoc,
owner-requested (Jahid, 2026-12-11); exp-039 strict stays the headline, exp-043's numbers stay exp-043's.

**Status: COMPLETE (2026-12-11).** All four arms run; results, verdict and the Colab run record are in
`notes.md` and the exp-045 row of `experiments/log.md`. In short: the prompt rule (C) did not raise
1-hop EM and cost 3-hop EM (not significant after Holm); the normaliser's small gain survives only the
pooled secondary test and sits mostly on the dev items it was written on.

| arm | what | where it runs |
|---|---|---|
| A | exp-043 qwen_prompted after mechanical repair, stored strict run (reference) | stored files |
| B | A + frozen entity normaliser | laptop CPU (`run.sh cpu_now`) |
| C | Qwen3.5-9B re-decode with prompt variant `single_lookup_v1` + exp-043's frozen repair | Colab L4 decode, laptop CPU rest |
| D | C + frozen entity normaliser | laptop CPU |

All arms: exp-039's 750-question eval250 set, seed 42, strict compile-execute. Pre-declared family
(ADR 0051 item 8): exact McNemar on EM, B/C/D vs A at hops 1/2/3, Holm m = 9; secondary pooled, Holm m = 3.

## Files

- `run.sh` — every step (see its header). `config_snapshot.json` — arms, commands, input hashes.
- `exemplar_provenance.json` — the few-shot pool is 89/89 MetaQA train questions, 0 overlap with the
  750 eval questions and with the vanilla test split.
- `metrics.json` / `metrics.tables.md` — `scripts/exp045_report.py` output, all four arms (COMPLETE).
- `notes.md` — run note.

## Laptop (CPU) — arm B and, later, C/D

1. Copy exp-043's stored files into this checkout's `runs/` (gitignored; copies, never links):
   `runs/exp-043/after/qwen_prompted/predictions/{results,config}.json` -> `runs/exp-045/inputs/A/`,
   `runs/exp-043/after/qwen_prompted/ce/` -> `runs/exp-045/inputs/A_ce/` (sha256 pinned in `run.sh`).
2. `bash experiments/exp-045/run.sh cpu_now` (check_inputs, arm_b, report).
3. After the Colab run: copy `MyDrive/thesis-exp-045/runs/exp-045/C/` -> `runs/exp-045/C/`, then
   `bash experiments/exp-045/run.sh cpu_after_gpu` (repair_c, after_cd, report). Complete the log row.

## Colab (GPU) — arm C decode only

`notebooks/exp-045_metaqa_1hop_colab.ipynb`: set `COMMIT` to the PR head SHA, L4 runtime, Run all.
Steps: eval-set check, 6-question smoke (2/hop), 750-row decode + gate, `results.json` + sha256 to
`MyDrive/thesis-exp-045/`, `runtime.unassign()`. Estimate (not measured): ~1–1.25 h (exp-039's
qwen_prompted decode measured 2,639 s on an L4).
