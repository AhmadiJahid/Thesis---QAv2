# exp-049 — MetaQA paraphrase-aware few-shot pool: the same 89 train items in their NTM train wording

ADR [0055](../../docs/adr/0055-exp-049-metaqa-paraphrase-aware-few-shot-pool.md). A check, not a new headline: exp-039
strict on eval250 stays the pre-registered headline; exp-048's numbers stay its own.

**Status: COMPLETE (2026-12-11). Negative result.** Results, checks, limits and the run record are in `notes.md` and
the exp-049 row of `experiments/log.md`. In short: with the decomposer's 89 few-shot exemplars reworded into their
MetaQA train NTM wording (pool'; decompositions unchanged), strict EM on exp-048's NTM 750 changes by raw +12 / +2 / -1,
repaired +5 / +9 / -9 and exp046_r -4 / -1 / -14 items of 250 per hop. **No cell of the pre-declared Holm family
(9 tests) is significant**; the two cells near p 0.05 uncorrected (raw 1-hop +12, exp046_r 3-hop -14) point in
opposite directions. pool' closes 13 of the 164 raw paraphrase-gap items, and at exp046_r the gap widens by 19
(117 -> 136). On vanilla eval250 pool' costs EM (raw -52 / 750, mostly 2-hop -42), a secondary with the decode-environment
confound the ADR declared. Matching the exemplars' wording does not fix the decoder's paraphrase loss; exp-046's
learned relation classifier stays the effective lever.

| arm | what | paired with |
|---|---|---|
| ntm_raw / _repaired / _exp046_r | NTM 750 decoded with pool'; strict; + exp-043 frozen repair; + exp-046 frozen R | exp-048 raw / repaired / exp046_r (primary) |
| van_raw / _repaired / _exp046_r | eval250 decoded with pool', same stages | exp-039 qwen_prompted / exp-043 / exp-046 A+R (vanilla check) |

## Files

- `run.sh` — every step (see its header). `pool_ntm_manifest.json` — pool' (train line indices, sha256s, counts; no
  text). `overlap_checks.json` — pool' and vanilla pool vs the 750 NTM questions and their eval250 forms: 0.
  `retrieval_preview_masking_only.json` — the pre-ADR masking-only preview (laptop).
- `metrics.json` / `metrics.tables.md` — `scripts/exp049_report.py` output (config `configs/exp049_report.json`).
  `notes.md` — run note.
- Decode settings: each decode gate checks them equal to `experiments/exp-039/run_configs/qwen_prompted.json` plus the
  pool' config and hash; run outputs (decodes, gates, the encoder retrieval preview, compile-execute dumps, the copied
  baselines) are in the gitignored `runs/exp-049/`.

## How to run

Decode on Colab with `notebooks/exp-049_metaqa_ntm_pool_colab.ipynb` (pins a9a734e), copy `runs/exp-049/{ntm,van}/decode/`
and `retrieval_preview.json` (into `runs/exp-049/colab/`) back, then on contabo (R needs torch; see `run.sh` header):
`PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-049/run.sh cpu_after_gpu`.
