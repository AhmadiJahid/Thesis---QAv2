# exp-047 run note

ADR [0053](../../docs/adr/0053-exp-047-metaqa-fresh-sample-generalisation-check.md) (and its
pre-decode-results amendment). A generalisation check, not a new headline: exp-039 strict on eval250
stays the pre-registered headline; exp-043's, exp-045's and exp-046's numbers stay theirs. Log row:
`experiments/log.md`, exp-047. Every number below is read from `metrics.json` / `metrics.tables.md`
(`scripts/exp047_report.py`) or, where marked, from the gitignored run outputs in `runs/exp-047/`.

## Commits and order

1. ADR 0053, the fresh-set builder change, configs, report and pre-run log row; code commit **f25c693**
   (the commit the notebook pins and the decode ran from). Notebook pin commit f053ef3 (one-line change
   to the notebook only).
2. Fresh set: seed 47, 250/hop of the vanilla test split, eval250 excluded
   (`eval_set_manifest.json`; `overlap_checks.json`: 0 lines per hop and 0 question texts shared with
   eval250, 0 of the 89 few-shot pool questions).
3. **Decode:** Colab L4, 2026-12-11 02:08-02:48 UTC, run id `20261211_020850`, from f25c693
   (`git.dirty` false in the run's config). Decode gate `ok`, every check true, settings diff vs exp-039
   qwen_prompted `{}`; 750 rows, 0 empty, 0 at max_new_tokens; `results.json` sha256
   `41c2ccc01b67b05783c4c08a0edc4b429df68e7c66537490a852b6f266c268bd` (`runs/exp-047/decode/`).
4. exp-046 merged into the branch (7f9841a); ADR 0053 amendment fills the exp-046 entries (family =
   12 tests) while the decode ran, before any fresh-set result existed (7a1ec55, disclosure bf5406c).
5. **CPU steps:** `run.sh cpu_after_gpu` on contabo at **bf5406c** (clean tree; every compile-execute
   dump records `git.commit` bf5406c and upstream decode commit f25c693), exit 0. Report written
   02:54 UTC; committed in d7e69a8.

**How the decode was executed (the only deviation).** The notebook's reviewed cells 1, 2 and 4 from
f053ef3 were `exec()`-ed inside an already-running Colab runtime with Drive already mounted, instead of
running the notebook top to bottom, and the final `runtime.unassign()` was replaced by a print (the
owner decides when the GPU stops). The decode commit, its settings and the decode gate are unaffected:
the gate checks the run's recorded commit, clean tree and settings, and passed.

## Results: strict EM on the fresh set (counts of 250 / 750)

| arm | 1-hop | 2-hop | 3-hop | all | compiled 1/2/3 |
|---|---|---|---|---|---|
| raw (exp-039 analogue) | 0.512 (128) | 0.604 (151) | 0.748 (187) | 0.621 (466) | 138 / 164 / 193 |
| repaired (exp-043 analogue) | 0.808 (202) | 0.828 (207) | 0.864 (216) | 0.833 (625) | 219 / 223 / 234 |
| repaired_norm (exp-045 B analogue) | 0.840 (210) | 0.828 (207) | 0.864 (216) | 0.844 (633) | 219 / 223 / 234 |
| exp046_t (A+T analogue) | 0.852 (213) | 0.828 (207) | 0.864 (216) | 0.848 (636) | 230 / 223 / 235 |
| exp046_r (A+R analogue) | 0.908 (227) | 0.844 (211) | 0.868 (217) | 0.873 (655) | 247 / 239 / 240 |
| exp046_tr (A+TR analogue) | 0.908 (227) | 0.844 (211) | 0.868 (217) | 0.873 (655) | 247 / 239 / 240 |
| oracle (KB ceiling, in no test) | 0.968 (242) | 1.000 (250) | 0.996 (249) | 0.988 (741) | 250 / 250 / 249 |

Bootstrap 95% CIs, any-hit, RHits@1 and executed counts: `metrics.tables.md`.

## Primary family (pre-declared; exact McNemar on EM, Holm m = 12, alpha 0.05)

| fix (a vs b) | hop | eval250 gain | fresh gain | gains:losses | Holm p | verdict |
|---|---|---|---|---|---|---|
| repair (repaired vs raw) | 1 | +74 | +74 | 74:0 | 1.3e-21 | replicated |
| repair | 2 | +57 | +56 | 56:0 | 3.1e-16 | replicated |
| repair | 3 | +28 | +29 | 29:0 | 3.7e-08 | replicated |
| normaliser (repaired_norm vs repaired) | 1 | +7 | +8 | 8:0 | 0.0469 | replicated |
| normaliser | 3 | +1 | 0 | 0:0 | 1 | opposite sign or zero |
| exp-046 T (exp046_t vs repaired) | 1 | +8 | +11 | 11:0 | 0.0068 | replicated |
| exp-046 R (exp046_r vs repaired) | 1 | +14 | +25 | 25:0 | 5.4e-07 | replicated |
| exp-046 R | 2 | +2 | +4 | 4:0 | 0.625 | same sign, not significant |
| exp-046 R | 3 | +1 | +1 | 1:0 | 1 | same sign, not significant |
| exp-046 TR (exp046_tr vs repaired) | 1 | +14 | +25 | 25:0 | 5.4e-07 | replicated |
| exp-046 TR | 2 | +2 | +4 | 4:0 | 0.625 | same sign, not significant |
| exp-046 TR | 3 | +1 | +1 | 1:0 | 1 | same sign, not significant |

Gains in items of 250. Outside the family (eval250 gain 0): normaliser hop 2, T hops 2 and 3, all 0 on
the fresh set too. Pooled over the 750 (descriptive): repair +159 (159:0), normaliser +8, T +11,
R +30, TR +30; no fix lost an EM item anywhere.

Verdicts: 7 of 12 cells replicated (repair x3, normaliser 1-hop, T 1-hop, R 1-hop, TR 1-hop; R and
TR are the same result counted twice, as pre-declared); 4 same sign, not significant (R/TR at 2 and 3 hops, eval250 gains of +2 and +1, too
small to be expected to reach significance on 250 items; ADR 0053 asks for power to be stated with the result); 1 zero (normaliser 3-hop, eval250 +1).

## Levels: fresh vs eval250 (descriptive only; different questions, no test)

| arm | 1-hop eval250 -> fresh | 2-hop | 3-hop | all |
|---|---|---|---|---|
| raw | 0.488 -> 0.512 | 0.628 -> 0.604 | 0.812 -> 0.748 | 0.643 -> 0.621 |
| repaired | 0.784 -> 0.808 | 0.856 -> 0.828 | 0.924 -> 0.864 | 0.855 -> 0.833 |
| exp046_r | 0.840 -> 0.908 | 0.864 -> 0.844 | 0.928 -> 0.868 | 0.877 -> 0.873 |
| oracle | 0.936 -> 0.968 | 1.000 -> 1.000 | 1.000 -> 0.996 | 0.979 -> 0.988 |

The raw eval250 levels equal exp-039's committed qwen_prompted strict EM
(`experiments/exp-039/metrics.json`: 0.488 / 0.628 / 0.812). On the fresh set the raw decode is a
little higher at 1 hop (+0.024) and lower at 2 hops (-0.024) and 3 hops (-0.064); overall 0.621 vs
0.643. So the fresh set is not uniformly harder or easier: at 3 hops it is harder for this pipeline
(the gap persists through every fix: 0.864-0.868 fresh vs 0.924-0.928 eval250), at 1 hop slightly
easier, and its 1-hop KB ceiling is higher (oracle 242/250 vs 234/250). All of these are single-sample
differences between two random 250-item draws and are not tested.

## Reading

- **7 of 12 cells replicate on questions none of the fixes was written on, and no cell reverses.** The repair replicates at all
  three hops with nearly the eval250 sizes (+74/+56/+29 vs +74/+57/+28). The normaliser's 1-hop gain
  replicates (+8 vs +7), even though on eval250 it sat mostly on the dev items it was written from
  (exp-045: dev +6/249, held-out +2/501); its Holm p (0.0469) is just under 0.05, so this cell is the
  fragile one. Its 3-hop eval250 gain (+1) does not recur (0).
- **exp-046's fixes replicate at 1 hop with a larger gain than on eval250:** T +11 (eval250 +8),
  R/TR +25 (eval250 +14). The repaired arm leaves more 1-hop items uncompiled on the fresh set
  (31 of 250 vs 24 on eval250, from `metrics.json` compiled counts and ADR 0052's context), so there is
  more for a coverage fix to recover.
- **Best fresh arm:** exp046_r (= exp046_tr in EM), 1-hop 0.908 vs the oracle's 0.968, a gap of
  15 items; 2/3-hop gains stay at +4/+1, because what remains there is mostly type_mismatch and
  execution failure, which neither fix touches (compile failures left in exp046_r: type_mismatch 21,
  cannot_infer_relation 2, unsupported_template 1; execution failures entity_not_in_kb 46,
  empty_result 13; `runs/exp-047/exp046_r/ce/metaqa_e2e_metrics.json`).
- Fallback use (`runs/exp-047/exp046_*/ce/metaqa_e2e_metrics.json`): T compiled 12 steps in 12 items;
  R 54 classifier steps in 50 items; TR 13 template + 41 classifier steps in 50 items. R newly
  compiled 50 items, 30 of them became EM.

## Honest limits

- **Same wordings.** The fresh sample is drawn from the same MetaQA test split, which uses the same
  161 question wordings as train and eval250 (ADR 0052 "Shared wordings"; every 1-hop question is an
  instance of a T pattern). So this shows the fixes generalise to **new questions and entities**, not
  to **new phrasing**. The T and R 1-hop gains in particular measure that the compiler parses MetaQA's
  own wordings on unseen questions.
- **exp-045's prompt variant (arms C/D) was not re-decoded** (one decode approved; ADR 0053 item 8),
  so exp-046's C/D +T/+R/+TR cells and the prompt variant itself have no fresh-set check.
- **exp-046's arms were applied to the repaired arm, not the normalised one**, as pre-declared (the
  fresh analogue of exp-046's input A). T/R combined with the normaliser was not measured.
- **TR is not item-for-item identical to R on the fresh set** (on eval250 it was): same EM on every
  hop and the same answers on 666 shared executed items, but one 3-hop item executes under R (not EM)
  and fails execution under TR (executed 218 vs 217). It changes no number in the family.
- **Pre-run scratch checks are disclosed in ADR 0053:** the oracle and the report were run once from
  the uncommitted tree as a plumbing check, and the T/R/TR compile-execute on a 4-item fixture on
  contabo; no decode, no fix EM was read from them.
- The raw arm is the exp-039 analogue on new questions, not a re-run of exp-039 (pinned venv on
  Colab, ADR 0053 item 4). The level comparison with eval250 is descriptive only; every fix gain is
  paired within the one fresh decode.
- Power: R/TR at 2 and 3 hops and the normaliser at 3 hops had eval250 gains of +1 or +2; an exact
  McNemar test needs at least 6 one-sided discordant pairs for p < 0.05, so "not significant" there is
  the expected outcome, and the sign is the informative part.

## Tests

See the PR description for the full-suite run at the head that adds this note.
