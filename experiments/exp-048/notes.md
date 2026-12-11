# exp-048 run note

ADR [0054](../../docs/adr/0054-exp-048-metaqa-ntm-paraphrase-check.md). A paraphrase check, not a new headline:
exp-039 strict on eval250 stays the pre-registered headline; exp-043's, exp-045's, exp-046's and exp-047's numbers
stay theirs. Log row: `experiments/log.md`, exp-048. Every number below is read from `metrics.json` /
`metrics.tables.md` (`scripts/exp048_report.py`) or, where marked, from the gitignored run outputs in `runs/exp-048/`.

## Commits and order

1. ADR 0054, the aligned-mode builder change, wording strata, configs, report, notebook and pre-run log row; code
   commit **185eb0d** (the commit the notebook pins and the decode ran from). Notebook pin commit 9765dd3 (one-line
   change to the notebook only).
2. NTM set: exp-039's eval250 items, same lines and order, question text from the same line of MetaQA's
   `{hop}-hop/ntm/qa_test.txt` (copy `000Justin000/agnav` @ 193d31cc, sha256-pinned in
   `configs/metaqa_eval_set_ntm250.json`). Answers and topic entity equal vanilla on 750/750; NTM text equals vanilla
   on 41/59/42 items; 750 distinct; few-shot pool overlap 0 (`eval_set_manifest.json`, `overlap_checks.json`).
   Wording strata fixed before the decode (`wording_strata.json`): unchanged 41/59/42, changed but a train wording
   17/8/2, new wording 192/183/206.
3. **Decode:** Colab L4, 2026-12-11 04:33-05:14 UTC, run id `20261211_043339`, from **185eb0d** (`git.dirty` false
   in the run's config). Decode gate `ok`, every check true, settings diff vs exp-039 qwen_prompted `{}`; 750 rows,
   0 empty, 0 at max_new_tokens; `results.json` sha256
   `402f05f0affe506097cd66b085add3d3e00bd5bfd161a33a88db71cfe3f796cc` (`runs/exp-048/decode/`, re-hashed on the
   laptop copy: equal).
4. main merged into the branch (4c2cbde); the full pre-run log row restored and the NTM-copy wording corrected per the
   PR #88 review (8f3e5a6). Neither touches the decode or any fix.
5. **CPU steps:** `run.sh cpu_after_gpu` on contabo at **8f3e5a6** (clean tree; every compile-execute dump records
   `git.commit` 8f3e5a6, `dirty` false, and upstream decode commit 185eb0d), exit 0. Report written 05:24 UTC;
   committed in e911ef3.

**How the decode was executed (the only deviation).** The reviewed notebook's cells 1, 2 and 4 from 9765dd3 were
`exec()`-ed inside an already-running Colab runtime with Drive already mounted, instead of running the notebook top to
bottom. Before that the operator deleted the leftover exp-047 archive copy on `/content` to free disk. The notebook
itself never calls `runtime.unassign()` (ADR 0054 item 6), so nothing was replaced there. The decode commit, its
settings and the decode gate are unaffected: the gate checks the run's recorded commit, clean tree and settings, and
passed.

## Results: strict EM on the NTM set (counts of 250 / 750)

| arm | 1-hop | 2-hop | 3-hop | all | compiled 1/2/3 |
|---|---|---|---|---|---|
| raw (exp-039 analogue) | 0.308 (77) | 0.372 (93) | 0.592 (148) | 0.424 (318) | 101 / 120 / 163 |
| repaired (exp-043 analogue) | 0.560 (140) | 0.584 (146) | 0.668 (167) | 0.604 (453) | 182 / 188 / 187 |
| repaired_norm (exp-045 B analogue) | 0.572 (143) | 0.584 (146) | 0.668 (167) | 0.608 (456) | 182 / 188 / 187 |
| exp046_t (A+T analogue) | 0.564 (141) | 0.584 (146) | 0.668 (167) | 0.605 (454) | 183 / 188 / 187 |
| exp046_r (A+R analogue) | 0.692 (173) | 0.712 (178) | 0.760 (190) | 0.721 (541) | 243 / 238 / 228 |
| exp046_tr (A+TR analogue) | 0.692 (173) | 0.712 (178) | 0.760 (190) | 0.721 (541) | 243 / 238 / 228 |
| oracle (KB ceiling, in no test) | 0.936 (234) | 1.000 (250) | 1.000 (250) | 0.979 (734) | 250 / 250 / 250 |

Bootstrap 95% CIs, any-hit, RHits@1 and executed counts: `metrics.tables.md`.

## Primary family (pre-declared; exact McNemar on EM, Holm m = 12, alpha 0.05)

| fix (a vs b) | hop | eval250 gain | NTM gain | gains:losses | Holm p | verdict |
|---|---|---|---|---|---|---|
| repair (repaired vs raw) | 1 | +74 | +63 | 63:0 | 2.6e-18 | replicated |
| repair | 2 | +57 | +53 | 53:0 | 2.4e-15 | replicated |
| repair | 3 | +28 | +19 | 19:0 | 1.5e-05 | replicated |
| normaliser (repaired_norm vs repaired) | 1 | +7 | +3 | 3:0 | 0.75 | same sign, not significant |
| normaliser | 3 | +1 | 0 | 0:0 | 1 | opposite sign or zero |
| exp-046 T (exp046_t vs repaired) | 1 | +8 | +1 | 1:0 | 1 | same sign, not significant |
| exp-046 R (exp046_r vs repaired) | 1 | +14 | +33 | 33:0 | 2.3e-09 | replicated |
| exp-046 R | 2 | +2 | +32 | 32:0 | 3.7e-09 | replicated |
| exp-046 R | 3 | +1 | +23 | 23:0 | 1.4e-06 | replicated |
| exp-046 TR (exp046_tr vs repaired) | 1 | +14 | +33 | 33:0 | 2.3e-09 | replicated |
| exp-046 TR | 2 | +2 | +32 | 32:0 | 3.7e-09 | replicated |
| exp-046 TR | 3 | +1 | +23 | 23:0 | 1.4e-06 | replicated |

Gains in items of 250. Outside the family (eval250 gain 0): normaliser hop 2, T hops 2 and 3, all 0 on NTM too.
Pooled over the 750 (descriptive): repair +135 (135:0; eval250 +159), normaliser +3, T +1, R = TR +88 (eval250 +17);
no fix lost an EM item anywhere.

Verdicts: 9 of 12 cells replicated: repair x3 and R/TR x3 (R and TR are the same result counted twice, as
pre-declared, so six distinct results); 2 same sign, not significant (normaliser 1-hop +3, T 1-hop +1); 1 zero
(normaliser 3-hop, eval250 +1).

## Secondary (descriptive, uncorrected)

**(a) NTM vs vanilla on the same items** (paired per item against the stored eval250 dumps, which the report checked
against their sha256 pins and the committed eval250 counts):

| arm | 1-hop NTM vs vanilla | 2-hop | 3-hop | all | NTM-only:vanilla-only (all) |
|---|---|---|---|---|---|
| raw (pre-declared) | 0.308 vs 0.488 (-45) | 0.372 vs 0.628 (-64) | 0.592 vs 0.812 (-55) | 0.424 vs 0.643 (-164) | 23:187, p 3.9e-33 |
| repaired | 0.560 vs 0.784 (-56) | 0.584 vs 0.856 (-68) | 0.668 vs 0.924 (-64) | 0.604 vs 0.855 (-188) | 25:213 |
| repaired_norm | 0.572 vs 0.812 | 0.584 vs 0.856 | 0.668 vs 0.928 | 0.608 vs 0.865 (-193) | 23:216 |
| exp046_t | 0.564 vs 0.816 | 0.584 vs 0.856 | 0.668 vs 0.924 | 0.605 vs 0.865 (-195) | 22:217 |
| exp046_r = exp046_tr | 0.692 vs 0.840 (-37) | 0.712 vs 0.864 (-38) | 0.760 vs 0.928 (-42) | 0.721 vs 0.877 (-117) | 28:145 |
| oracle | 0.936 vs 0.936 | 1.000 vs 1.000 | 1.000 vs 1.000 | 0.979 vs 0.979 (0) | 0:0 |

Paired 95% CI of the raw all-hop difference: -0.219 [-0.253, -0.184]. Per-hop CIs and p-values: `metrics.tables.md`.

**(b) T vs R** (ADR 0054 item 9b, stated in advance as a hypothesis): T's gain eval250 -> NTM +8 -> +1 / 0 -> 0 /
0 -> 0; R's +14 -> +33 / +2 -> +32 / +1 -> +23. exp046_r vs exp046_t on NTM, R-only:T-only: 32:0 / 32:0 / 23:0
(p 4.7e-10 / 4.7e-10 / 2.4e-07, uncorrected).

**(c) Wording strata** (EM counts NTM / vanilla on the same items, all hops):

| stratum (n) | raw | repaired | exp046_t | exp046_r | oracle | NTM fix gains |
|---|---|---|---|---|---|---|
| unchanged (142) | 72 / 71 | 114 / 112 | 115 / 113 | 116 / 114 | 138 / 138 | repair +42, norm +1, T +1, R +2 |
| changed, train wording (27) | 15 / 13 | 23 / 21 | 23 / 22 | 23 / 22 | 25 / 25 | repair +8, norm +1, T 0, R 0 |
| changed, new wording (581) | 231 / 398 | 316 / 508 | 316 / 514 | 402 / 522 | 571 / 571 | repair +85, norm +1, T 0, R +86 |

Per-hop strata: `metrics.tables.md`.

## Reading

- **Paraphrase costs the pipeline a lot.** On the same 750 items, the raw decode loses 164 EM items net to the NTM
  wording (0.643 -> 0.424, 23:187), at every hop (-45 / -64 / -55). The oracle is unchanged (0:0 at every hop),
  so the items, answers and KB are the same: the loss is in the decomposer and compiler, not in the data.
- **The whole loss sits in the new-wording stratum, and decode-environment drift is negligible.** On the 142
  unchanged items (NTM text = vanilla text, so the prompt differs at most in case and whitespace) the raw decode gets
  72 EM vs 71 on vanilla (16/16, 27/26, 29/29 per hop), and every later arm differs by at most 2 items. These are net
  counts, not item-level identity; they bound the environment drift ADR 0054 item 6 warned about at about one item in
  142. The 581 new-wording items carry the loss: raw 231 vs 398 (-167), i.e. more than the whole all-items gap; the
  27 changed-but-train-wording items are +2.
- **The repair still works on new wording, with smaller gains** (+63/+53/+19 vs +74/+57/+28; pooled +135 vs +159),
  and it does not close the gap: after repair the gap is wider (-188 vs -164 raw), because the repair recovers fewer
  items on NTM than on vanilla.
- **T's template gain essentially vanishes on new wording.** +8 -> +1 at 1 hop, and 0 in the new-wording stratum.
  T's fallback compiled 1 step in 1 item on NTM (`runs/exp-048/exp046_t/ce/metaqa_e2e_metrics.json`,
  `step_fallback`), against 9 steps on eval250 (`experiments/exp-046/metrics.json`, per_arm A+T, step_fallback). ADR 0054 item 9b allowed that the decoder might rewrite a
  paraphrased question back into a train step wording, which would keep T's coverage; it largely does not. This
  is consistent with the exp-046 review's caveat that T's eval250 gain was template memorisation of MetaQA's own wordings.
- **R's learned relation classifier generalises, and its gain grows on paraphrases**: +33 / +32 / +23 vs +14 / +2 / +1
  on eval250, 86 of its 88 pooled gains in the new-wording stratum. It compiled 152 more items than repaired
  (709 vs 557) with 188 classifier steps in 152 items, 88 of those items becoming EM (`runs/exp-048/exp046_r/ce/metaqa_e2e_metrics.json`).
  The compile failure it removes is `cannot_infer_relation` (repaired 124 items -> R 3).
- **R recovers part of the paraphrase gap.** The NTM-vs-vanilla gap at exp046_r is -117 items (0.877 -> 0.721, -0.156),
  against -164 (-0.219) for raw and -188 (-0.251) for repaired, R's input. So R's gap is 47 items (29%) smaller than
  raw's and 71 items (38%) smaller than its input's; the 71 equals R's gain growth (88 on NTM vs 17 on vanilla). Per
  hop, the gap at R vs raw: -37 vs -45, -38 vs -64, -42 vs -55 (18%, 41%, 24% smaller). About 0.16 of EM is still
  lost to wording at the best arm.
- **Best NTM arm:** exp046_r (= exp046_tr), EM 0.692 / 0.712 / 0.760 vs the oracle's 0.936 / 1.000 / 1.000. What is
  left: compile failures type_mismatch 34, unsupported_template 4, cannot_infer_relation 3; execution failures
  entity_not_in_kb 59, empty_result 35 (`runs/exp-048/exp046_r/ce/metaqa_e2e_metrics.json`). The decode itself
  also changes shape on paraphrases: 173 of 250 1-hop NTM questions were decoded to one step line
  (`runs/exp-048/decode/decode_gate.json`, `step_lines_per_hop`); the vanilla count was not computed here.
- **TR = R item for item on NTM**: same 615 executed items with identical EM and Jaccard (checked on
  `runs/exp-048/exp046_{r,tr}/ce/analysis/answer_details.json`); TR compiled 2 of the 188 fallback steps by template
  instead of the classifier, with the same outcome.

## Honest limits

- **Third-party NTM copy.** The official release (Google Drive) refused automated download, and the pinned vanilla
  mirror has no `ntm/` folder, so the NTM files come from `000Justin000/agnav` @ 193d31cc, sha256-pinned. Its vanilla
  files are byte-identical to the pinned mirror's, and every one of the 39,093 NTM lines keeps the vanilla answer and
  topic entity. A second public repository (`daniel-x-guo/COMP9444-Group-Project`) holds byte-identical NTM files;
  that shows the content is the same, not that it has an independent origin.
- **One kind of paraphrase.** NTM is machine round-trip translation (English -> French -> English), not human
  rewording; other paraphrase kinds were not tested.
- **exp-045's prompt variant (arms C/D) was not re-decoded** (one decode; ADR 0054 item 10), so exp-046's C/D cells
  and the prompt variant have no paraphrase check.
- **exp-046's arms were applied to the repaired arm, not the normalised one**, as pre-declared. T/R combined with the
  normaliser was not measured.
- **Secondary tests are uncorrected and descriptive** (NTM vs vanilla, T vs R, strata). The NTM-vs-vanilla
  difference mixes wording with decode-environment drift (pinned venv vs exp-039's Colab Python); the unchanged
  stratum bounds the drift but does so with net counts on 142 items.
- **The oracle does not see the wording**: it builds decompositions from the topic entity and gold answers, so it is
  identical to vanilla by construction (0:0). It is a check on the alignment, not evidence about paraphrase.
- Power: the normaliser (+7/+1) and T (+8) had small eval250 gains; on NTM they are +3, 0 and +1, so the sign is the
  informative part, and T's +1 against +8 is a drop, not just low power.
- No rule of any fix was written or tuned on NTM text; the pre-run checks (set build, overlap, strata, the vanilla
  pin check on exp-045 B) are disclosed in ADR 0054.

## Tests

See the PR description for the full-suite run at the head that adds this note.
