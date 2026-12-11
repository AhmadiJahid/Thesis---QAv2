# exp-046 — MetaQA compiler coverage: train-derived step templates (T) and a relation classifier (R)

ADR [0052](../../docs/adr/0052-exp-046-metaqa-compiler-coverage-train-templates-and-relation-classifier.md).
Post-hoc, owner-requested (Jahid, 2026-12-11); exp-039 strict stays the headline; exp-043's and
exp-045's numbers stay theirs. CPU only, stored predictions, no new decode.

**Status: COMPLETE (2026-12-11).** Results, checks and reading in `notes.md` and the exp-046 log row.
In short: R lifts 1-hop strict EM on every input (D+R 0.900 vs D 0.820; oracle 0.936), surviving Holm;
T alone gives about half of that; T then R equals R alone; 2/3-hop barely move.

| arm | what |
|---|---|
| A / C / D | stored strict runs: exp-043 qwen_prompted after repair; exp-045 C; exp-045 D (C + normaliser) |
| X+T | X with the train-derived templates as a compile fallback |
| X+R | X with the relation classifier as a compile fallback |
| X+TR | X with T, then R |
| oracle | exp-043's strict oracle run (gold-like decompositions): the ceiling, in no test |

Pre-declared (ADR 0052 items 7-8): primary = exact McNemar on EM, each of the 9 fixed arms vs its input,
hops 1/2/3, Holm m = 27; secondary = pooled, Holm m = 9.

## Files

- `run.sh` — every step. `config_snapshot.json` — commits, input hashes, frozen artifact hashes.
- `train_build_summary.json` — label derivation counts, T coverage/accuracy and R accuracy on the
  held-out train slice (no eval data).
- `relation_head.json` — R's frozen head (sha256 pinned in `configs/metaqa_relation_classifier_exp046.json`).
- `metrics.json` / `metrics.tables.md` — `scripts/exp046_report.py` output. `notes.md` — run note.

## How to run

1. Copy (never link) the stored inputs into `runs/exp-046/inputs/` of the checkout:
   exp-043 `runs/exp-043/inputs/qwen_prompted/{results,config}.json` -> `exp039_qwen_prompted/`;
   exp-045 `runs/exp-045/inputs/A/` -> `A/`; exp-045 `runs/exp-045/C/predictions/` -> `C/`;
   stored strict runs -> `stored/{exp039_qwen_prompted_ce (exp-043 before/qwen_prompted/ce), A_ce, C_ce, D_ce,
   oracle_ce (exp-043 before/oracle/ce)}`.
2. `bash experiments/exp-046/run.sh build` (train only; R needs torch) — already done; its outputs are committed.
3. `bash experiments/exp-046/run.sh all` (check_inputs, identity, arms, report).

## Other eval sets (exp-047)

The fixes are kg-eval configs, so any eval-set compile-execute config runs them:
`python scripts/run_metaqa_compile_execute.py --config <eval-set config> --kg-eval-config metaqa_kg_eval_tr.json ...`
(`metaqa_kg_eval_{t,r,tr}.json`, or `metaqa_kg_eval_entnorm_{t,r,tr}.json` with the exp-045 normaliser).
R needs torch + transformers and downloads intfloat/e5-small-v2 at the pinned revision.
