# exp-047 — MetaQA generalisation check: the frozen fixes on a fresh 250/hop sample

ADR [0053](../../docs/adr/0053-exp-047-metaqa-fresh-sample-generalisation-check.md) (with its
pre-decode-results amendment). A check, not a new headline: exp-039 strict on eval250 stays the
pre-registered headline; exp-043's, exp-045's and exp-046's numbers stay theirs.

**Status: COMPLETE (2026-12-11).** Results, checks, limits and the run record are in `notes.md` and the
exp-047 row of `experiments/log.md`. In short: on 750 questions disjoint from eval250, every fix's
eval250 gain recurs with the same sign except the normaliser's +1 at 3 hops. Under the pre-declared
Holm family (12 tests) the repair replicates at all three hops, and the normaliser, exp-046 T and
exp-046 R/TR replicate at 1 hop; R/TR at 2/3 hops are same sign, not significant. Best fresh arm
exp046_r: 1-hop EM 0.908 vs the oracle's 0.968. The fresh sample shares MetaQA's 161 question
wordings, so this is generalisation to new questions and entities, not to new phrasing.

| arm | what (fresh set) | eval250 analogue |
|---|---|---|
| raw | exp-039's qwen_prompted decode, unchanged but the question file, strict | exp-039 qwen_prompted |
| repaired | raw + exp-043's frozen repair | exp-043 qwen_prompted after |
| repaired_norm | repaired + exp-045's frozen entity normaliser | exp-045 B |
| exp046_t / _r / _tr | repaired + exp-046's frozen T / R / T-then-R | exp-046 A+T / A+R / A+TR |
| oracle | gold-like decompositions: the KB ceiling, in no test | exp-039 oracle |

## Files

- `run.sh` — every step (see its header). `eval_set_manifest.json` — the fresh set (line indices and
  question hashes, no text). `overlap_checks.json` — 0 overlap with eval250 and the few-shot pool.
- `metrics.json` / `metrics.tables.md` — `scripts/exp047_report.py` output (config
  `configs/exp047_report.json`). `notes.md` — run note.
- Decode settings: the decode gate checks them equal to `experiments/exp-039/run_configs/qwen_prompted.json`;
  run outputs (decode, gate, compile-execute dumps) are in the gitignored `runs/exp-047/`.

## How to run

Decode on Colab with `notebooks/exp-047_metaqa_fresh_colab.ipynb` (pins f25c693), copy
`runs/exp-047/decode/` back, then on contabo (R needs torch; see `run.sh` header):
`PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-047/run.sh cpu_after_gpu`.
