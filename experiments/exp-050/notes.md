# exp-050 run note

ADR [0056](../../docs/adr/0056-exp-050-metaqa-paraphrase-augmented-relation-classifier.md). A labelled post-hoc check,
not a new headline: exp-039 strict on eval250 stays the pre-registered headline. Log row: `experiments/log.md`, exp-050.
Every number below comes from `metrics.json` / `metrics.tables.md` (`scripts/exp050_report.py`) or
`train_build_summary.json`. Numbers marked *(runs)* come from the gitignored dumps in `runs/exp-050/` on contabo.

**Result: null on the pre-declared family. There is a small, consistent NTM gain that is significant only pooled
(secondary), and vanilla is unchanged.** On exp-048's NTM 750, R2 changes strict EM over R by +4 / +2 / +4 items of
250 per hop. None of the 3 Holm-corrected tests is significant. Pooled over the 750 (secondary, uncorrected), it is
+10 with 11:1 discordant pairs (exact p 0.0063). That closes 10 of the 117-item paraphrase gap at the R stage. On
vanilla eval250 and on exp-047's fresh sample, R2 and R agree on EM for every item (0 discordant pairs). The NTM gain
is also in-distribution by construction: at the question level, all 250 NTM 1-hop test wordings appear among the NTM
train wordings R2 was trained on.

## Commits and order

1. Reservation on main: 2707243 (exp-050 log row, ADR 0056 index row).
2. Builder and kg-eval config: cb696a3. The first contabo build stopped at the R-reproduction check: exp-046's head
   retrained from the reproduced labels matched to 6.1e-06, not bit-exact. 2d16fcb set a declared tolerance (1e-4).
3. **Build** on contabo at 2d16fcb (MetaQA train, the KB, and eval question text for the dedup only): exit 0.
4. **Freeze: d4fa838.** It holds the R2 head (sha256 `d1a79e16773633fe0b9430506d5fd631b6b831bd66f0a809d2c8152378075471`),
   `configs/metaqa_relation_classifier_exp050.json`, ADR 0056 (the family), `run.sh` (pins the sha), the report config
   and the tests. The report script itself was left out of that commit by mistake and added in 1189717, still before any
   eval-set run. The files built on contabo were byte-compared with the committed ones after the pull: identical.
5. **Eval-set runs** on contabo at 1189717 (`run.sh all`, tmux, exit 0, 2026-12-11 09:22-09:35 CET). Steps: inputs
   (sha256-pinned copies), identity, arms, report.

## Checks (ran, observed)

- **Recipe reproduced.** The vanilla label rows rebuilt with exp-046's code hash to exp-046's `labels_sha256` `8200b6b2…`.
  The R head retrained from them has the same classes and max |diff| 6.1e-06 (coef) / 3.5e-06 (intercept). NTM
  alignment holds on all 96,106 lines. The extended dedup (1,358 distinct eval questions, vanilla eval250 + NTM 750,
  each line checked in both wordings) dropped 0 lines beyond exp-046's 2.
- **Flag-off identity and R reproduction on the data** (`run.sh identity`, at the freeze gate). For each of ntm / van /
  fresh, the stored repaired predictions compiled with `metaqa_kg_eval.json` reproduce the stored repaired dumps, and
  with `metaqa_kg_eval_r.json` the stored R dumps: **18/18 files identical** (line-ending-blind sha256). No pipeline
  code changed. The gate refuses unless the fallback code and R equal exp-046's merge commit 7f9841a.
- Baselines: every dump hashes to its pin and reproduces its committed per-hop counts (the report refuses otherwise).
- R2's em lost vs the repaired input: **0 / 0 / 0** (ntm / van / fresh), as ADR 0052 item 2 requires.
- Tests: `python -m unittest tests.test_exp050_r2`: 15 OK. Full suite on the laptop: 780 tests, failures=1, errors=19,
  the same FAIL/ERROR list as main at 2707243 (765 tests, 1 / 19). The 13 extra skips are data-dependent tests that
  skip in a `.worktrees/` checkout.

## Training side (held-out train slice, descriptive; `train_build_summary.json`)

| held-out labelled lines (9,067 each) | R gold mask | R2 gold mask | R end to end | R2 end to end |
|---|---|---|---|---|
| vanilla | 9,057 (0.9989) | 9,061 (0.9993) | 8,936 (0.9856) | 8,935 (0.9854) |
| NTM | 8,515 (0.9391) | 9,034 (0.9964) | 8,534 (0.9412) | 8,884 (0.9798) |

Grouped by vanilla wording pattern (5 folds; both heads trained without the fold's templates, gold mask on the fold's
lines): vanilla R 0.9990 / R2 0.9932; NTM R 0.9217 / R2 0.9502. So on train-distribution paraphrases, R2 fixes most of
R's NTM errors. On templates it never saw, it gains 2.9 points on NTM and loses 0.6 on vanilla. R saw 188 unique masked
texts, R2 1,186 (140,048 weighted lines).

## Results (eval sets; strict EM counts of 250 per hop)

| set | repaired | R | R2 | R2 - R | R2-only : R-only |
|---|---|---|---|---|---|
| NTM hop 1 / 2 / 3 | 140 / 146 / 167 | 173 / 178 / 190 | 177 / 180 / 194 | +4 / +2 / +4 | 5:1 / 2:0 / 4:0 |
| NTM all (750) | 453 | 541 (0.721) | 551 (0.735) | +10 | 11:1 |
| eval250 hop 1 / 2 / 3 | 196 / 214 / 231 | 210 / 216 / 232 | 210 / 216 / 232 | 0 / 0 / 0 | 0:0 each |
| fresh hop 1 / 2 / 3 | 202 / 207 / 216 | 227 / 211 / 217 | 227 / 211 / 217 | 0 / 0 / 0 | 0:0 each |

- **Primary (Holm over 3):** hop 1 p 0.219 (Holm 0.438), hop 2 p 0.5 (0.5), hop 3 p 0.125 (0.375). Every hop is **no
  significant difference**, so the pre-declared overall reading is "no detectable difference". Every hop's sign is
  positive, and the paired-bootstrap CIs are [+0.000, +0.036], [+0.000, +0.020] and [+0.004, +0.032]. As the ADR stated
  in advance, a hop needs at least 7 one-directional discordant pairs to pass Holm, and the largest here is 5:1.
- **Secondary, NTM pooled:** +10/750, 11:1, exact p 0.0063 uncorrected, CI [+0.005, +0.023].
- **Secondary, vanilla eval250 and fresh:** 0 discordant pairs at every hop. Reading: "not worse than R beyond the
  margin" (CI [0, 0]). R2 never changes an EM outcome on vanilla wording. *(runs)* Its step decisions differ from R's
  on 2 eval250 items, 0 fresh items and 28 NTM items.
- **Gap closed** (R stage; eval250 R minus NTM R): 37 / 38 / 42 per hop (117 pooled). R2 closes 4 / 2 / 4 (10, about
  9%). The gap is mostly the decoder's NTM decompositions, which no compiler fallback can reach (ADR 0054 item 6, ADR
  0056 item 5d). *(runs)* On NTM, 152 items carry an R fallback record and 150 carry an R2 record.
- **Wording strata:** all 10 gained items are in `changed_new_wording` (+4 / +2 / +4). The `unchanged` and
  `changed_train_wording` strata do not move.

## Reading and limits

- Training on NTM train paraphrases lifts R's accuracy on held-out NTM train lines a lot (0.941 -> 0.980 end to end).
  On the eval set the lift is small (+10/750) and not significant per hop. The step classifier's wording errors were
  already a small part of R's NTM failures. Most of what is left is upstream: the decoder's decompositions, entity and
  type failures, and non-executing chains.
- **Threat (ADR 0056 item 6).** NTM train and test are the same MT system on the same 161 templates, and every NTM
  1-hop test wording occurs among NTM train wordings. Any NTM gain is therefore in-distribution for NTM-style
  paraphrase, and this run says nothing about other paraphrase sources. The grouped train-side check (+2.9 points on
  unseen templates' NTM lines) is the only number that touches unseen wordings, and it is a train-distribution number.
- R2 costs nothing measurable on vanilla wording (eval250 and fresh unchanged item for item). The grouped check shows a
  0.6-point vanilla loss on unseen templates at train level, which never surfaced on the eval sets.
- Post-hoc and owner-authorised; exp-039 strict stays the headline.
