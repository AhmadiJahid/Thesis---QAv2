# exp-050 — MetaQA paraphrase-augmented relation classifier: exp-046's R retrained on vanilla + NTM train 1-hop (R2)

ADR [0056](../../docs/adr/0056-exp-050-metaqa-paraphrase-augmented-relation-classifier.md). A labelled post-hoc check,
not a new headline: exp-039 strict on eval250 stays the pre-registered headline.

**Status: COMPLETE (2026-12-11). Null on the pre-declared family.** R2 vs R on exp-048's NTM 750: +4 / +2 / +4 items of
250 per hop, none significant after Holm (raw p 0.219 / 0.5 / 0.125; Holm p 0.438 / 0.5 / 0.375). Pooled +10/750 (11:1 discordant, exact p 0.0063,
secondary and uncorrected): 10 of the 117-item gap at the R stage closed. Vanilla eval250 and exp-047 fresh are unchanged
item for item (0 discordant). Every NTM 1-hop test wording occurs among the NTM train wordings, so any NTM gain is
in-distribution for NTM-style paraphrase. Details: `notes.md`.

R2 = exp-046's relation classifier recipe (frozen e5-small-v2 + logistic head, KB-derived labels, topic masked, seed 42,
held-out split by line) with each MetaQA 1-hop TRAIN line also given in its NTM wording (same label by line alignment).
It is applied exactly like R, through `configs/metaqa_kg_eval_r2.json`, to stored repaired predictions; no decode.

| arm | input (stored repaired predictions) | paired with |
|---|---|---|
| ntm_r2 | exp-048 NTM 750 repaired | exp-048 exp046_r (primary, Holm over 3 hops) |
| van_r2 | eval250, exp-043 A | exp-046 A+R (vanilla check) |
| fresh_r2 | exp-047 fresh 750 repaired | exp-047 exp046_r (second vanilla-wording check) |

## Files

- `relation_head_r2.json` — the frozen R2 head (sha256 pinned in `configs/metaqa_relation_classifier_exp050.json` and
  `run.sh`). `train_build_summary.json` — build counts, the R recipe reproduction, held-out and grouped accuracies for
  R and R2 in both wordings, and the NTM train/test wording overlap (counts only).
- `run.sh` — every step (see its header). `metrics.json` / `metrics.tables.md` — `scripts/exp050_report.py` output
  (config `configs/exp050_report.json`). `notes.md` — run note.
- Run outputs (inputs, identity re-runs, arms, copied baselines, train rows) are in the gitignored `runs/exp-050/`.

## How to run

On contabo (R2 needs torch), in tmux, from a clean worktree next to the data folder:
`PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-050/run.sh build` (already done, frozen), then
`... run.sh all` (inputs, identity, arms, report).
