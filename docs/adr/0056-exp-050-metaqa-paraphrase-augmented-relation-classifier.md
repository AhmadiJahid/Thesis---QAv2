# 0056 — exp-050: MetaQA paraphrase-augmented relation classifier — exp-046's R retrained on vanilla + NTM train 1-hop questions (R2)

- **Status:** accepted (Jahid, 2026-12-11, relayed by the lead session: new experiments of the assistant's design
  authorised for tonight, CPU on contabo, no GPU). Design, tests and family are the implementer's (ml-engineer), his to
  reverse. Written and committed together with the frozen R2 head **before any eval-set run with R2** (and before the
  identity re-runs on the eval sets). The primary question, the metrics and the Holm family below are fixed at this
  commit.
- **Amends** nothing. ADR [0052](./0052-exp-046-metaqa-compiler-coverage-train-templates-and-relation-classifier.md)
  (exp-046: R), [0053](./0053-exp-047-metaqa-fresh-sample-generalisation-check.md) (exp-047: fresh sample),
  [0054](./0054-exp-048-metaqa-ntm-paraphrase-check.md) (exp-048: NTM set) and
  [0055](./0055-exp-049-metaqa-paraphrase-aware-few-shot-pool.md) (exp-049: NTM train pin) stay in force. exp-050 is a
  labelled post-hoc follow-up beside them.
- **Context:** exp-046's relation classifier R (frozen e5-small-v2 + a logistic head over 13 (relation, direction)
  labels, trained on masked MetaQA vanilla TRAIN 1-hop questions with KB-derived labels) generalised to MetaQA's NTM
  paraphrases: on exp-048's NTM 750, R over the repaired input gains +33 / +32 / +23 per hop (140 / 146 / 167 ->
  173 / 178 / 190 of 250). A paraphrase gap remains at that stage: 658/750 (0.877) on vanilla eval250 (exp-046 A+R) vs
  541/750 (0.721) on the NTM wording of the same items (exp-048 exp046_r). exp-049 showed that rewording the decoder's
  few-shot exemplars does not close it. R saw only 188 distinct masked wordings in training. MetaQA ships NTM versions of
  its TRAIN questions too (exp-049 pinned and line-aligned them). Question: **does training the same classifier on
  vanilla + NTM train 1-hop questions close more of the gap, without hurting vanilla?**

## Implementer's decisions

1. **R2 = exp-046's recipe with one change, the training lines** (`scripts/exp050_build_r2.py`,
   `configs/exp050_r2_build.json`). Everything except the training lines is read from exp-046's own build config and
   frozen R config: encoder `intfloat/e5-small-v2` @ `ffb93f3b...`, "query: " prefix, mean pooling, L2 norm, max length
   64; masking (`[MOVIE]` forward, `[PERSON]` reverse, `configs/masking.json`); multinomial logistic regression C = 10,
   max_iter 5000, seed 42, trained on unique masked build-split texts weighted by line count; held-out split
   `random.Random(42)` 10% of train lines, by line; `entity_choice = joint_max_prob`, `min_entity_len 2`,
   `max_candidates 8` **copied** from R's frozen config (not re-chosen, so the head is the only thing that differs).
   - **Recipe reproduced first.** The builder rebuilds exp-046's vanilla label rows with exp-046's code; their jsonl
     hashes to exp-046's recorded `labels_sha256` (`8200b6b2...`; checked, refused otherwise). A head retrained from them
     equals R's frozen head in classes and within 1e-4 in every coefficient: measured max |diff| 6.1e-06 (coef),
     3.5e-06 (intercept). Not bit-exact because exp-046 embedded the texts in a different batch order (its grouped
     CV ran first) and padded batches differ in the last float bits; the tolerance is declared in the build config.
   - **NTM lines.** `1-hop/ntm/qa_train.txt` from the pinned commit exp-048/049 used (`000Justin000/agnav` @ `193d31cc`,
     sha256 `ae5afd9b...` = `configs/metaqa_pool_ntm_train.json` `ntm_train.1`, tested). The builder re-checks on all
     96,106 lines: one bracketed entity equal to the vanilla topic, the same answer field (refused otherwise); 13,875 NTM
     lines equal their vanilla line after normalisation. **Labels are identical by alignment:** each kept vanilla row
     gets one NTM row with the vanilla row's label set, split and wording pattern (the group key below). Lines whose NTM
     text equals the vanilla text therefore count twice in the weighted training pairs ("lines doubled").
   - **Eval-text dedup, extended to the new wording.** exp-046 dropped train lines whose vanilla text equals an eval250
     question (2 lines). R2 also drops a line (both wordings) when its vanilla or NTM text (brackets removed,
     case-folded) equals a question of eval250 or of the exp-048 NTM 750: 0 (the 2 lines matching any of the 1,358 distinct eval questions are exp-046's 2) more lines. The exp-047 fresh
     sample is not in the dedup list, as it was not for R (R2 and R are compared on it under the same condition).
   - **Training size.** R: 188 unique masked texts (70,024 lines). R2: 1,186 unique texts (140,048 lines).
   - **Frozen:** head `experiments/exp-050/relation_head_r2.json` (one line, no newline), sha256
     `d1a79e16773633fe0b9430506d5fd631b6b831bd66f0a809d2c8152378075471`, pinned in `configs/metaqa_relation_classifier_exp050.json` (checked by the loader) and in
     `experiments/exp-050/run.sh` (`R2_HEAD_SHA`, checked before every eval-set step). Parameters: the same 33,360,000-
     parameter encoder (asserted under the 8e9 `retrieval` ceiling) plus a 13 x 384 head.
2. **Held-out train measurements (descriptive; `experiments/exp-050/train_build_summary.json`).** The same held-out
   lines in both wordings (NTM held-out lines are paraphrases of vanilla held-out lines; none of their paraphrases is in
   R2's training).

   | held-out, labelled lines | R gold mask | R2 gold mask | R end to end | R2 end to end |
   |---|---|---|---|---|
   | vanilla (9,067) | 9,057/9,067 (0.9989) | 9,061/9,067 (0.9993) | 8,936/9,067 (0.9856) | 8,935/9,067 (0.9854) |
   | NTM (9,067) | 8,515/9,067 (0.9391) | 9,034/9,067 (0.9964) | 8,534/9,067 (0.9412) | 8,884/9,067 (0.9798) |

   Gold mask = the gold topic masked, predicted label in the line's label set. End to end = the fallback exactly as the
   compiler calls it (entity matcher, KB admissibility, `joint_max_prob`), label in the set and entity = topic.
   **Grouped by wording pattern** (5 folds over exp-046's vanilla patterns; R-fold and R2-fold are both trained without
   the fold's patterns, R2-fold also without those patterns' NTM lines), gold mask on the fold's lines: vanilla R
   81,841/81,926 (0.9990) / R2 81,369/81,926 (0.9932); NTM R 75,514/81,926 (0.9217) / R2 77,844/81,926 (0.9502). These are train-distribution numbers: NTM's train
   and test paraphrases come from the same MT system over the same templates (item 5).
3. **Arms (CPU, contabo torch venv, `experiments/exp-050/run.sh`).** R2 is applied exactly like R: a new kg-eval config
   `configs/metaqa_kg_eval_r2.json` = `metaqa_kg_eval.json` + `relation_classifier_config:
   metaqa_relation_classifier_exp050.json` (tested: the only non-comment difference, the same key set as
   `metaqa_kg_eval_r.json`). No code changes: the fallback code, R and the compile-execute script must equal exp-046's
   merge commit `7f9841a` (gate), so flag-off identity holds by construction, and `run.sh identity` re-checks it on the
   data: each set's stored repaired predictions, compiled with the base config, must reproduce the stored repaired dumps,
   and with `metaqa_kg_eval_r.json` the stored R dumps (line-ending-blind sha256). The inputs (sha256-pinned copies):
   - **ntm** (primary): exp-048's NTM repaired predictions (`90a7e0ca...`); baseline R = exp-048 `exp046_r`.
   - **van** (vanilla check): exp-043 A = exp-046 input A on eval250 (`7b1eb053...`); baseline R = exp-046 A+R.
   - **fresh** (second vanilla-wording check): exp-047's fresh repaired predictions (`bbb5568c...`); baseline R =
     exp-047 `exp046_r`.
   Each through the unchanged strict compile-execute of its set (`metaqa_compile_execute_{ntm250,eval250,fresh250}.json`,
   seed 42). No rule is changed or written from eval text; nothing is retuned.
4. **Primary question and family (pre-declared; `scripts/exp050_report.py`, `configs/exp050_report.json`).** Per hop
   h in {1, 2, 3}: exact two-sided McNemar test on EM, **ntm_r2 vs ntm_r**, paired item by item on the same 250 NTM
   items. **Holm over the 3 tests at alpha 0.05** (ADR 0036). Baselines = the stored per-item dumps, refused unless their
   sha256s (CRLF -> LF) equal the pins (ntm/van = `configs/exp049_report.json`'s, tested equal; fresh recorded from
   contabo before any R2 run) and they reproduce the committed per-hop EM counts.
   - **Verdict per hop:** *R2 higher* / *R2 lower* (Holm p < 0.05, by the sign of the paired difference), else *no
     significant difference*. **Overall:** "R2 closes more of the paraphrase gap than R" if at least one hop is *R2
     higher* and none is *R2 lower*; "R2 hurts on NTM" if any hop is *R2 lower*; otherwise "no detectable difference".
   - Power, stated in advance: the smallest Holm threshold is 0.05 / 3 = 0.0167; an exact two-sided McNemar test reaches
     it only with at least 7 discordant pairs all in one direction (more when discordance runs both ways). R2 and R only
     act on steps the template compiler cannot parse, so discordance is limited to items with such a step.
5. **Secondary (descriptive, uncorrected).**
   - **(a) Vanilla eval250, R2 vs R per hop** (and pooled): the same paired test, plus a non-inferiority-style reading:
     "not worse than R beyond the margin" when the lower end of the paired-bootstrap 95% CI (10,000, seed 42) of
     EM(R2) - EM(R) is >= -0.02 (5 of 250); otherwise "cannot exclude a loss of more than the margin". Not a test.
   - **(b) Fresh sample, R2 vs R per hop:** the same as (a).
   - **(c) NTM pooled over hops**, R2 vs R.
   - **(d) Gap closed (counts):** gap = EM(eval250, R) - EM(NTM, R); closed = EM(NTM, R2) - EM(NTM, R); per hop and
     pooled. The gap also carries the decoder's different decompositions on NTM (ADR 0054 item 6), which no compiler
     fallback can reach, so the share closed is a description, not a measured fraction of a reachable gap.
   - **(e) exp-048's wording strata** (fixed before exp-048's decode): per stratum x hop, EM counts of R2 and R on NTM.
   - **(f) Gains over the repaired input** for R and R2 on each set, and R2's em lost vs input (must be 0, ADR 0052
     item 2).
   - Levels: per arm x hop EM, any-hit, RHits@1, compiled, executed with seeded bootstrap 95% CIs.
6. **The in-distribution threat, stated plainly.** NTM train and NTM test are the same MT system (French round trip,
   beam search) applied to the same 161 MetaQA templates. R2 is trained on the paraphrases that system produces for
   MetaQA's train questions, so any NTM gain may be **in-distribution for NTM-style paraphrase** (the MT system's habits
   on these templates), not robustness to general rephrasing. Measured before any eval-set run, at the question level:
   **250** of the 250 NTM 1-hop eval questions have a wording (topic masked) that occurs among the
   853 NTM 1-hop train wordings, against 58 among the vanilla train wordings
   (250 in either). R acts on the decoder's steps, not on the question, so this bounds the overlap only
   loosely; but at the question level the NTM 1-hop test set is **entirely** inside R2's training wordings (every one of
   its 250 masked wordings occurs among the NTM train wordings), so an NTM gain here does not license a claim about
   other paraphrase sources. The grouped check of item 2 (NTM lines of templates held out of training) is the only
   number here that speaks to wordings R2 has not seen, and it is a train-distribution number. A fair
   test of general rephrasing needs paraphrases from a different source; none is in scope.
7. **Not in scope:** no decode; no change to the compiler, T, the repair, the normaliser or R; no retuning of C,
   the entity choice or the encoder; 2/3-hop train questions are not added (R was trained on 1-hop only, and so is R2).

## Disclosure

Before this ADR was committed, on contabo at `2d16fcb`: `scripts/exp050_build_r2.py` ran once to completion (a first
run at `cb696a3` stopped at the R-reproduction check, whose exact-equality tolerance was then set to the declared 1e-4).
It reads MetaQA train files, the KB and, for the dedup and the item-6 overlap count, the eval question text; no eval
answer, decomposition, decode or compile-execute. No eval-set run with R2 (or with R, for the identity check) has been
made. The report ran only on synthetic arms in `tests/test_exp050_r2.py`.

## Consequences

- If R2 is higher on NTM at some hop (Holm) and the vanilla readings hold, paraphrase-augmented training of the step
  classifier is a cheap, train-only lever on the paraphrase gap, with the item-6 caveat on what kind of paraphrase it
  covers. If nothing moves, R's remaining NTM failures are not wording the classifier misreads (they are decoder
  decompositions out of a fallback's reach, or entity / type failures), and the thesis says so.
- exp-039 strict on eval250 stays the pre-registered headline; exp-050, like exp-046..049, is a labelled post-hoc check.

## Alternatives considered

- **Re-choosing entity_choice on the new held-out slice:** would make two things differ; kept fixed.
- **Fine-tuning the encoder on NTM:** a different method, more parameters to freeze; the question is about the data.
- **Adding NTM 2/3-hop train questions:** R2 classifies single steps; multi-hop questions are not steps, and adding them
  would change the label construction, not only the wording.
