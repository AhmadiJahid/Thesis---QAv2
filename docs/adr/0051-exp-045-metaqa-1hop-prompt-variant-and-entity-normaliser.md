# 0051 — exp-045: MetaQA 1-hop fix — a single-lookup prompt variant and a frozen entity normaliser

- **Status:** accepted (Jahid, 2026-12-11, relayed by the lead session; both fixes and one paid Colab
  L4 run approved). How each fix works is the implementer's (ml-engineer), his to reverse. Written
  and committed **before the GPU run and before any arm-C/D number exists**; the normaliser rule list
  is frozen at this commit (item 6).
- **Amends** nothing. ADR [0045](./0045-metaqa-direct-kg-evaluation-eval-set-and-metric-mapping.md)
  (exp-039 strict = the pre-registered headline) and ADR [0049](./0049-exp-043-post-hoc-mechanical-compile-repair-of-exp-039.md)
  (exp-043 repair) stay in force; exp-045 is a labelled follow-up beside them.
- **Context:** after exp-043, prompted Qwen3.5-9B MetaQA strict EM is 0.784 / 0.856 / 0.924 at
  1/2/3 hops; the oracle's 1-hop EM is 0.936. Re-counted for this ADR from exp-043's
  `after/qwen_prompted` dumps (250 1-hop items): 196 EM; 16 KB-ceiling misses (non-EM executed items,
  exactly the oracle's 16 misses: same-title films merged in kb.txt); 24 compile failures (the model
  splits a single lookup into 2+ steps, e.g. "1. Did X act in any films? 2. What movies did X star
  in?", or uses wording no template knows); 11 execution failures (7 tag lookups spelled with
  capitals, "What movies are about James Cameron?" -> the person, not the lowercase tag; 4 entity
  strings carrying extra words: quotes, "the video game", "the documentary", "spoken in"); 3 other
  partial answers.

## Decided by Jahid (2026-12-11)

1. Two fixes, four arms on exp-039's 750-question eval250 set (seed 42, strict compile-execute):
   **A** exp-043 qwen_prompted after repair (stored files, reference); **B** A + entity clean-up
   (CPU); **C** the new prompt (GPU re-decode) + exp-043's frozen repair, no clean-up; **D** C +
   entity clean-up. One paid Colab L4 run for C's decode.

## Implementer's decisions

2. **What exp-039 did, kept identical.** exp-039's qwen_prompted arm was **unguided**: `guided: false`
   in `configs/decomposer_metaqa_eval250.json`, prompt `prompt_unguided.md` (sha256 `473221aa...`, in
   its run snapshot), every row `prompt_hop_count: null`, `hop_count_source: "gold"` (the gold depth is
   a label for per-hop reporting only; it never reaches the prompt). Exemplars: k = 3 (model folder),
   `few_shot_source: similarity` = e5-small-v2 cosine over the KB-masked questions of
   `few_shot/few_shot_decompositions.json` (27 / 31 / 31 exemplars for 1/2/3 hops, one combined
   ranking, no hop filter, self-exclusion on), shown with no hop line. Arm C changes only the prompt
   file and the exemplar guarantee below; no gold hop count is given to the model.
3. **Exemplar provenance (asserted).** All 89 pool questions are MetaQA **train** questions (vanilla
   `qa_train.txt` of the mirror revision exp-039 pinned, f8385409); 0 overlap with the 750 eval
   questions and 0 with the 39,093-line vanilla test split; every 1-hop exemplar is single-step,
   every 2/3-hop exemplar multi-step (`scripts/exp045_exemplar_check.py` ->
   `experiments/exp-045/exemplar_provenance.json`). The decoder re-asserts 0 overlap with the
   questions it decomposes before it loads the model (`prompt_variant.assert_pool_disjoint_from_eval`).
4. **Prompt variant `single_lookup_v1`** (`configs/decomposer_metaqa_eval250_single_lookup.json`,
   read through `src/prompt_variants.py`): (a) `prompt_unguided_single_lookup.md` = exp-039's
   unguided prompt plus one rule line, "- If a single lookup answers the question, write exactly one
   step."; (b) `few_shot_min_single_step: 1`: when the 3 most similar exemplars hold no single-step
   exemplar, the 3rd is replaced by the highest-ranked single-step exemplar of the same ranking (the
   other two and their order are untouched). The rule is applied to every query alike and reads no
   gold hop count; each row records `already_present` / `swapped`. Without the `prompt_variant` key
   (every earlier config) the decoder is unchanged: tested by a dry run of both configs
   (`tests/test_prompt_variants.py`).
5. **Entity normaliser** (`scripts/metaqa_entity_normaliser.py`, `configs/metaqa_entity_normaliser.json`,
   on only through `configs/metaqa_kg_eval_entnorm.json` / `metaqa_compile_execute_eval250_entnorm.json`).
   Gold-blind: it sees the entity string a compiled step names, the step's relation, the KB side, and
   kb.txt's spellings. The unchanged exact lookup runs first, so an item that resolved before cannot
   change; the one exception, `tags_lowercase`, can only change a value that is not lowercase, and every
   has_tags object in kb.txt is lowercase. With the flag off, a local re-run of A's strict
   compile-execute writes dumps byte-identical to exp-043's stored ones (checked 2026-12-11).
6. **Freeze rule.** The rules were written from exp-043 **dev-split** items only
   (`experiments/exp-043/dev_split.json`, 83/hop), reading the failed lookups of all four exp-043 arms
   before and after repair, and are frozen at the commit that adds this ADR. Rules and the dev items
   behind them:
   - `tags_lowercase` — a has_tags value is lowercased first: 1-hop dev lines 213, 218, 221, 223, 224
     (qwen_prompted after), 216 (mistral_prompted after);
   - `strip_type_prefix` with the one prefix "the novel" — 3-hop dev line 5 (qwen_prompted, "Who
     wrote the novel Child of God?");
   - `casefold_unique` — a string matching no entity exactly is matched ignoring case when exactly one
     KB entity has that fold — 2-hop dev line 216 (mistral_ft after, "the night of the hunter").
   **Not included, though named when the fix was approved:** surrounding quotes, "the movie \"X\"",
   "the video game", "the documentary", "the TV series", and the "described with" wording. Every
   failed lookup of that kind in exp-043's outputs is a **held-out** item (1-hop held-out lines 47, 187,
   199, 225, 226), so adding them would fit the rule list to the test. "can/are described by" -> "are
   about" is already exp-043's `relation_synonym` rule; after it, the remaining failures are the
   capitalised tags that `tags_lowercase` handles. Dev and held-out are reported separately (item 8).
7. **Pipeline for C/D.** The decode's strict compile-execute (BEFORE), then exp-043's unchanged repair
   (`scripts/exp043_repair_predictions.py`, frozen at 0025a42) on its non-executed items, then strict
   compile-execute = arm C and strict + normaliser = arm D, all on the same repaired predictions. B is
   the normaliser on A's stored repaired predictions (sha256 `7b1eb053...`). A is exp-043's stored
   strict run, not recomputed.
8. **Statistics (pre-declared here, before the GPU run).** Per arm x split (all / dev / held-out) x hop
   (1, 2, 3, all): EM, any-hit, RHits@1, compiled, executed, each with exp-043's seeded percentile
   bootstrap 95% CI (10,000 resamples, seed 42; `scripts/exp045_report.py` reusing
   `exp043_report.cell` and `metaqa_arm_report`). **Primary family:** exact McNemar on EM for B vs A,
   C vs A, D vs A at hops 1, 2, 3 — **9 tests, Holm** (ADR 0036). **Secondary:** the same three
   comparisons pooled over all 750 items, Holm m = 3. No C-vs-D or B-vs-D test is in either family
   (descriptive only). Until C/D exist the family is incomplete and no Holm value is reported.
9. **Decode venue.** Colab L4, `notebooks/exp-045_metaqa_1hop_colab.ipynb`, the docs/compute.md
   environment (Python 3.13.9 venv, torch 2.10.0+cu128, requirements pins; refuses on drift),
   Qwen3.5-9B 4-bit NF4, greedy, max_new_tokens 256, seed 42 — exp-039's qwen_prompted command with
   `--config decomposer_metaqa_eval250_single_lookup.json`. A 6-question smoke (2/hop) runs first; the
   notebook releases the runtime at the end.

## Consequences and limits

- C vs A changes the prompt **and** the decode run: exp-039 ran on Colab's own Python with a patched
  torchvision, not the pinned venv, and Qwen3.5-9B's hub revision was not pinned then (the notebook
  records it now). Decode drift between runs is not zero (exp-041: a prompting re-run reproduced
  586/600 stored MuSiQue decompositions). C - A therefore bounds the prompt effect plus that drift.
- Both fixes are post-hoc and owner-requested; exp-039 strict stays the headline and exp-043's
  numbers stay exp-043's.
- The guarantee touches every query, not only 1-hop ones (the gold hop is not used), so it can cost
  2/3-hop EM; the per-hop table shows whether it did.

## Note (2026-12-11, PR #85 review I-4): a held-out arm-B number existed before the freeze

Item 6 says the rule list was frozen at the commit that adds this ADR (e664d18, 02:08:54 +03:00). A
full 750-item arm-B trial, `runs/exp-045/scratch/B_try`, was run at 01:59:29 +03:00 from uncommitted
code (commit 5d7d243, dirty tree), **before** that freeze, so an arm-B number over the held-out items
existed before the rules were frozen. Its normaliser config sha256 is `261c7aad...`, the same as the
committed file on an LF checkout and as the final run's record (the `ecf1cd6c...` hash quoted in review
is that file with CRLF endings; the contents are byte-identical); the rule ids are identical; B_try's
four dumps are byte-identical to the final arm B's, so no outcome changed. The uncommitted Python code it
ran is not recoverable. Details: `experiments/exp-045/notes.md`, "Disclosure".
