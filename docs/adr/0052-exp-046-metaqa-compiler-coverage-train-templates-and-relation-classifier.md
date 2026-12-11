# 0052 — exp-046: MetaQA compiler coverage — train-derived step templates (T) and a learned relation classifier (R)

- **Status:** accepted (Jahid approved both fixes on 2026-12-11, relayed by the lead session). How
  each fix works is the implementer's (ml-engineer), his to reverse. Written and committed **before
  any evaluation on the 750 eval questions**; T and R are frozen at the commit that adds this ADR
  (item 6).
- **Amends** nothing. ADR [0045](./0045-metaqa-direct-kg-evaluation-eval-set-and-metric-mapping.md)
  (exp-039 strict = the pre-registered headline), [0049](./0049-exp-043-post-hoc-mechanical-compile-repair-of-exp-039.md)
  (exp-043 repair) and [0051](./0051-exp-045-metaqa-1hop-prompt-variant-and-entity-normaliser.md)
  (exp-045) stay in force. exp-046 is a labelled post-hoc follow-up beside them.
- **Context:** after exp-045, prompted Qwen3.5-9B writes 232/250 1-hop questions as one step (arm C),
  but the strict template compiler cannot parse many steps. Re-counted for this ADR from the stored
  dumps (counts only, no failure text read): 1-hop compile failures A 24 (cannot_infer_relation 16,
  unsupported_template 8), C 23 (14, 9), D 23 (14, 9); 2/3-hop compile failures are mostly
  type_mismatch and unsupported_template. exp-045's notes list 12 of C's 23 as single-step wordings
  such as "What film genre is Disraeli?".

## Decided by Jahid (2026-12-11)

1. Two compiler-coverage fixes, CPU only, on stored predictions: (T) extend the compiler's
   step-to-relation phrasings, derived only from MetaQA **train** data; (R) a small encoder with a
   learned head mapping a step (topic entity masked) to (relation, direction), trained on MetaQA train
   1-hop questions, used as a fallback when no template matches.

## Implementer's decisions

2. **Where they act.** `scripts/evaluate_decompositions.py::compile_decomposition` gains a `fallback`
   argument. The exp-039 per-step compiler is moved unchanged into `_compile_step`; a step is offered
   to the fallback only when `_compile_step` raised `unsupported_template` or `cannot_infer_relation`
   for it. So every step that compiled before compiles to the same op, an item that executed before is
   untouched, and a fix can add EM but never remove it (`em_lost_vs_input`, reported, must be 0). For a
   placeholder step (`[#k]`) the fallback supplies only the relation: the unchanged compiler still
   decides the op from the wording and raises `type_mismatch` in strict mode. A fallback with no
   answer leaves the compiler's own failure class. `type_mismatch` failures are never offered.
3. **Flags.** On only through a kg-eval config key: `step_templates_config` (T) and/or
   `relation_classifier_config` (R): `configs/metaqa_kg_eval_{t,r,tr}.json` and
   `configs/metaqa_kg_eval_entnorm_{t,r,tr}.json` (the exp-045 normaliser config plus the key). Each
   differs from its base config only in those keys (tested). `run_metaqa_compile_execute.py` gains
   `--kg-eval-config`, so any eval-set config (eval250 now, exp-047's fresh sample later) runs any
   variant: `--config <eval-set config> --kg-eval-config metaqa_kg_eval_tr.json`. **Flag off is
   byte-identical:** the four analysis dumps of exp-039 qwen_prompted (exp-043 BEFORE), exp-043 AFTER
   (= exp-045 A), exp-045 C and exp-045 D are reproduced by sha256 on the laptop and on contabo
   (`experiments/exp-046/run.sh identity`).
4. **Labels (train only).** Every line of `metaqa/vanilla_mirror/1-hop/vanilla/qa_train.txt` (the
   mirror revision exp-039 pinned; sha256 in `experiments/exp-046/train_build_summary.json`) is a
   question with a bracketed topic. With `metaqa_gold_path_check.PathOracle.matches(topic, 1, gold)`
   (one edge, both directions, the `keep_topic` convention a 1-hop answer follows), the edges whose
   image equals the gold set are the line's label set: 77,759 lines have exactly one (they train T and
   R), 13,234 have 2+ (e.g. the director also wrote every film; kept for measurement only), 5,111 have
   none (same-title films merged in kb.txt). 2 train lines whose text equals an eval250 question are
   dropped; the eval question files are read for that and nothing else, and no eval answer, topic,
   decomposition or decode is read by the builder. `random.Random(42)` holds out 10% of train lines
   (9,611); T and R are built on the other 86,493 and measured on the held-out slice.
5. **T.** A train question with its topic masked is a wording pattern ("what film genre is [E]"); its
   label is the majority label of its unambiguous build-split lines; kept when support >= 5 and purity
   >= 0.8: 160 of 161 patterns (`configs/metaqa_step_templates_exp046.json`, written by
   `scripts/exp046_build_step_models.py templates`). A step matches when the whole step (case,
   spacing and a trailing "?" aside) is a pattern with any text in the slot; the slot text is the
   entity, resolved by the unchanged executor lookup (plus the exp-045 normaliser in the D arms); a
   movie keeps ADR 0045 item 8's "the film" handling. Most literal pattern first. Held-out train:
   coverage 9,611/9,611, correct (label in the label set and entity = topic) 9,061/9,067 labelled.
   MetaQA reuses a fixed set of wordings across its splits, so held-out coverage is near 1 by
   construction; it measures the builder, not generalisation to model wording.
6. **R.** intfloat/e5-small-v2 at revision `ffb93f3b...` (33,360,000 parameters, asserted under the 8e9
   default ceiling as role `retrieval`), "query: " prefix, mean pooling, L2 norm, frozen; a
   multinomial logistic-regression head (C = 10, seed 42) over the 13 labels the train split has,
   trained on the unique masked build-split texts weighted by line count. Masking uses the repo's
   placeholders (`configs/masking.json`): `[MOVIE]` when the topic is the movie (forward), `[PERSON]`
   for any other value (the masker has only these two). At compile time the entity candidates are the
   word-bounded exact KB-entity mentions in the step (the `entity_mentions` rule of
   `metaqa_gold_path_check.py`), up to 8, longest first; a label is admissible for a candidate only
   if the arm's own executor lookup resolves it on that side with at least one edge of that relation
   (KB only, no gold); the choice between `longest_admissible` and `joint_max_prob` was made on the
   held-out train slice (`joint_max_prob`: 8,936/9,067 labelled lines correct end to end, vs 8,785 for
   `longest_admissible`). Trained on 188 unique masked texts (70,024 lines). Held-out train, gold mask:
   9,057/9,067 labels correct (0.9989). Grouped 5-fold by wording pattern on the build split (each
   fold's patterns never trained on): 81,841/81,926 (0.9990) - MetaQA's wordings are close paraphrases
   of each other, so this too is an optimistic proxy for model-written steps. Head sha256
   `b0c301d264c5e928b7e4ca87f5c3bf4c26d41a9991d5587849dbfd7bcb82a8c0`, pinned in
   `configs/metaqa_relation_classifier_exp046.json` and checked by the loader (the file has no line
   ending, so its hash is the same on any checkout).
7. **Arms (declared here, before any run on the 750).** On exp-039's eval250 (750 = 250/hop), strict,
   seed 42, CPU: inputs **A** (exp-043 qwen_prompted after repair), **C** (exp-045 C), **D** (C's
   predictions + exp-045 normaliser), each as its stored run; and for each input **+T**, **+R**,
   **+TR** (T first, then R) = 9 fixed arms. No arm where R replaces the templates. The oracle (exp-043's
   strict oracle run, 1-hop 0.936) is reported as the ceiling in every table and is in no test.
8. **Statistics.** Per arm x split (all / exp-043 dev / held-out) x hop (1, 2, 3, all): EM, any-hit,
   RHits@1, compiled, executed with exp-043's seeded bootstrap 95% CIs (`scripts/exp046_report.py`
   reusing `exp043_report.cell`, `exp045_report.mcnemar_cell` / `run_family`). **Primary family:**
   exact McNemar on EM, each fixed arm vs its own input, at hops 1, 2, 3 — **27 tests, Holm**.
   **Secondary:** the same nine comparisons pooled over the 750, Holm m = 9. T vs R and T vs TR are
   descriptive only. Because a fix can only add EM (item 2), every discordant pair is a gain; the
   test still asks whether the gains exceed chance-level zero.
9. **Venue.** contabo (8 CPU cores, Python 3.12 venv: torch 2.10.0+cpu, transformers 5.5.4,
   scikit-learn 1.8.0) for the R build and all 750-item arms; the laptop venv has no torch. T needs no
   torch.
10. **Generalisation set (exp-047).** The same frozen T and R and the same kg-eval configs apply
    unchanged to exp-047's fresh 250/hop test sample through `--kg-eval-config`; that run is the
    lead's, later.

## Consequences and limits

- **Shared wordings (review of PR #87):** every eval 1-hop question is itself an instance of a T pattern (250/250, with the captured entity equal to the gold topic; 40 2-hop and 57 3-hop questions also match a pattern, all with the wrong entity). A 1-hop step that restates its question is therefore covered by construction, so the 1-hop gain measures that the compiler now parses MetaQA's own question wordings, not generalisation to new phrasing. exp-047's fresh sample shares the same 161 wordings and cannot test that either.
- Both fixes are post-hoc and owner-requested; exp-039 strict stays the headline.
- A fix only reaches items whose decomposition failed to compile for an unparsed step; items lost to
  `type_mismatch`, execution failures or wrong answers are out of reach by design.
- T's patterns are MetaQA's own question wordings. Model steps that copy MetaQA wording (the few-shot
  exemplars are MetaQA train questions) are the ones T can recover; that is a train-data effect, not a
  leak, but it means T's gain says nothing about other datasets.
- R's gold-mask and pattern-grouped accuracies are measured on train questions, whose wording is
  narrower than model steps; R's admissibility filter uses the KB (which entity sides and relations
  exist) and is part of the method.

## Alternatives considered

- **Hand-written templates from eval failures.** Would fit the 750; ruled out by the brief.
- **Fine-tuning the encoder.** A linear head over frozen e5 is enough for 13 labels and keeps the
  freeze a single small file; fine-tuning adds no evidence the head lacks.
- **R replacing the templates.** Would let a classifier error change items that compiled before;
  kept out of the arm list to keep it small.
