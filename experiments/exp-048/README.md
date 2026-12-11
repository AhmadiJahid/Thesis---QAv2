# exp-048 — MetaQA paraphrase check: the frozen fixes on MetaQA's official NTM paraphrases of eval250

ADR [0054](../../docs/adr/0054-exp-048-metaqa-ntm-paraphrase-check.md). A check, not a new headline: exp-039 strict
on eval250 stays the pre-registered headline; exp-043's, exp-045's, exp-046's and exp-047's numbers stay theirs.

**Status: COMPLETE (2026-12-11).** Results, checks, limits and the run record are in `notes.md` and the exp-048 row
of `experiments/log.md`. In short: on the same 750 eval250 items reworded by MetaQA's NTM paraphrases (581 of them in
a wording no train question uses), the raw pipeline loses 164 EM items net (0.643 -> 0.424; the oracle is unchanged).
Under the pre-declared Holm family (12 tests) the repair replicates at all three hops and exp-046 R (= TR) replicates
at all three hops with larger gains than on eval250 (+33/+32/+23 vs +14/+2/+1); the normaliser (+3 at 1 hop) and
exp-046 T (+1 at 1 hop, eval250 +8) are same sign, not significant; the normaliser at 3 hops is zero. This is consistent with T's
eval250 gain being template memorisation; R's classifier generalises and shrinks the paraphrase gap to 117 items (0.877 -> 0.721).

| arm | what (NTM set) | eval250 analogue |
|---|---|---|
| raw | exp-039's qwen_prompted decode, unchanged but the question file, strict | exp-039 qwen_prompted |
| repaired | raw + exp-043's frozen repair | exp-043 qwen_prompted after |
| repaired_norm | repaired + exp-045's frozen entity normaliser | exp-045 B |
| exp046_t / _r / _tr | repaired + exp-046's frozen T / R / T-then-R | exp-046 A+T / A+R / A+TR |
| oracle | gold-like decompositions: the KB ceiling, in no test (does not see the wording) | exp-039 oracle |

## Files

- `run.sh` — every step (see its header). `eval_set_manifest.json` — the NTM set (eval250's line indices, vanilla
  and NTM question hashes, per-item "NTM = vanilla" flags; no text). `overlap_checks.json` — pairing with eval250
  and 0 overlap with the few-shot pool. `wording_strata.json` — unchanged / changed-train-wording / new-wording per
  item, fixed before the decode.
- `metrics.json` / `metrics.tables.md` — `scripts/exp048_report.py` output (config `configs/exp048_report.json`).
  `notes.md` — run note.
- Decode settings: the decode gate checks them equal to `experiments/exp-039/run_configs/qwen_prompted.json`;
  run outputs (decode, gate, compile-execute dumps, the copied vanilla eval250 dumps) are in the gitignored
  `runs/exp-048/`.

## How to run

Decode on Colab with `notebooks/exp-048_metaqa_ntm_colab.ipynb` (pins 185eb0d), copy `runs/exp-048/decode/` back,
then on contabo (R needs torch; see `run.sh` header):
`VANILLA_EXP045_B=<exp-045 B ce dir> PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-048/run.sh cpu_after_gpu`.
