# 0054 — exp-048: MetaQA paraphrase check — the pipeline and its frozen fixes on MetaQA's official NTM paraphrases of eval250

- **Status:** accepted (Jahid, 2026-12-11, relayed by the lead session: new experiments of the assistant's design
  and one paid Colab L4 decode authorised for tonight). Design, tests and family are the implementer's
  (ml-engineer), his to reverse. Written and committed **before the NTM decode and before any fix or any
  compile-execute has been run on the NTM questions**. The primary question, the metrics and the Holm family below
  are fixed at this commit.
- **Amends** nothing. ADR [0045](./0045-metaqa-direct-kg-evaluation-eval-set-and-metric-mapping.md) (eval250,
  strict compile-execute), [0049](./0049-exp-043-post-hoc-mechanical-compile-repair-of-exp-039.md) (repair),
  [0051](./0051-exp-045-metaqa-1hop-prompt-variant-and-entity-normaliser.md) (normaliser),
  [0052](./0052-exp-046-metaqa-compiler-coverage-train-templates-and-relation-classifier.md) (T, R) and
  [0053](./0053-exp-047-metaqa-fresh-sample-generalisation-check.md) (exp-047, fresh sample) stay in force. exp-048 is
  a labelled check beside them.
- **Context:** every eval250 question, and every exp-047 fresh question, uses one of MetaQA's own train wordings: the
  exp-046 review found that T (step templates built from train wordings) matches 250/250 eval250 1-hop questions, and
  ADR 0053's amendment states that the fresh sample shares the same wordings, so exp-047 tests new questions of the
  same wordings, not new phrasing. The eval250 gains of the frozen fixes, T's above all, may therefore be wording
  memorisation. MetaQA ships an official paraphrase set for exactly this: **NTM** (each vanilla question translated to
  French and back by a neural MT model with beam search, entities kept; official README).

## Implementer's decisions

1. **The NTM source and its alignment (verified before any decode).**
   - The pinned vanilla mirror (`camazlucas/MetaQA` @ f8385409, ADR 0045) holds **no ntm folder** at that revision (its
     only other commit is the initial one), and the official Google Drive folder still refuses automated download
     (gdown: HTTP 401, 2026-12-11). The NTM files are taken from a public GitHub repository that commits the release's
     1/2/3-hop `vanilla/` and `ntm/` `qa_test.txt`: `000Justin000/agnav` pinned at commit `193d31cc` (2020-12-17),
     `datasets/MetaQA/{hop}-hop/ntm/qa_test.txt`, sha256 `c12821d7...` / `2dc3dfd4...` / `49ab9984...`
     (`configs/metaqa_eval_set_ntm250.json`, which records the full hashes).
   - Why it is accepted: (a) the same repository's three vanilla `qa_test.txt` are **byte-identical** to the pinned
     mirror's (sha256 `c57e9c2c...` / `b1c4f1ad...` / `f4c2a801...`); (b) a second, independent public repository
     (`daniel-x-guo/COMP9444-Group-Project`) holds byte-identical ntm files (same git blob sha); (c) the alignment the
     README states holds on every line (below).
   - **Alignment: yes, line for line.** The NTM files have the vanilla line counts (9,947 / 14,872 / 14,274), and on
     **all 39,093 lines** the NTM line carries the vanilla line's answer field unchanged and exactly one bracketed topic
     entity equal to the vanilla one. NTM text equals the vanilla text (brackets removed, case and whitespace folded)
     on 1,444 / 3,495 / 2,685 lines. The builder re-checks all of this (`whole_file_alignment` in the manifest).
2. **Design: the paired one.** The items are **exactly exp-039's eval250 items** (same 0-based lines, same order); only
   the question text is the NTM line. So every NTM arm compares item by item with exp-039 / 043 / 045 / 046 on
   eval250. `scripts/build_metaqa_eval_set.py` gains optional config keys `align_manifest` + `paraphrase` (no draw):
   the items of the named manifest are re-read from the pinned vanilla files and checked against its question sha256s;
   the NTM file must match its pinned sha256 and line count; each item must keep the vanilla answer field and topic
   entity (refused otherwise); the 750 NTM texts must be distinct (the scorer keys gold by question text). Without the
   keys the builder is unchanged (exp-039's and exp-047's manifests still reproduce; their tests pass). Committed:
   `experiments/exp-048/eval_set_manifest.json` (line indices, vanilla and NTM question sha256s, per-item
   "NTM text = vanilla text" flags; no text). On the 750 items: answers and topic equal vanilla on 750/750; NTM text
   equals vanilla on **41 / 59 / 42** items per hop; 750 distinct NTM questions.
3. **Topic-entity marking: handled exactly as vanilla, no extra gold.** NTM marks the topic entity with brackets, like
   vanilla. The pipeline never sees brackets: the builder writes the question with brackets removed (the vanilla
   `refined_{h}hop.txt` format), the decoder reads that text, and the compiler finds entities in the decomposition by
   string match against the KB. The bracketed entity goes only to `topics_{h}hop.txt`, which only the oracle reads
   (as on eval250). Because NTM keeps the entity string verbatim (topic equal on every line), the pipeline gets
   exactly the information it gets on vanilla: the entity string inside unbracketed text. NTM also changes case and
   function words around the entity (e.g. a capitalised first word); that is part of the new wording and is not
   normalised away.
4. **Wording strata, fixed before the decode** (`scripts/exp048_wording_strata.py` ->
   `experiments/exp-048/wording_strata.json`, question text only, no decode). Each item is `unchanged` (NTM text =
   vanilla text), `changed_train_wording` (changed, but its masked wording is a vanilla **train** wording of that hop)
   or `changed_new_wording`. Counts per hop 1/2/3: unchanged 41 / 59 / 42; changed_train_wording 17 / 8 / 2;
   changed_new_wording **192 / 183 / 206** (581 of 750). Vanilla eval250: 250/250 train wordings at every hop. At 1 hop
   T's frozen templates match the whole question for 250/250 vanilla items and **73/250 NTM items**. So this set does
   test new wording: about three quarters of the items are worded in a way no train question is.
5. **Few-shot pool.** exp-039's decode retrieves exemplars from `few_shot/few_shot_decompositions.json` (89 MetaQA
   train questions). `scripts/exp048_overlap_check.py` asserts 0 pool questions equal an NTM question after
   `prompt_variants.normalize_question`, that the NTM set's items are eval250's in order, and that the files on disk
   are the committed build; `run.sh` runs it after building the set and before the smoke and the decode. Laptop
   result: `experiments/exp-048/overlap_checks.json` (pool overlap 0; pairing true at every hop; 750 distinct).
6. **The decode = exp-039's qwen_prompted, one change.** `run_decomposer.py --model qwen3_5_9b --config
   decomposer_metaqa_ntm250.json --seed 42 --quantization 4bit`; the config is `decomposer_metaqa_eval250.json` with
   `questions_template_key` -> `metaqa/ntm250` and no other non-comment key changed (tested). Unguided, original
   `prompt_unguided.md`, e5-small similarity few-shot, k = 3, greedy, max_new_tokens 256: not the exp-045 prompt
   variant. GPU gate as exp-047's: free VRAM >= 10 GiB before launch, a 6-question smoke that must stay on the
   similarity few-shot path, then the decode gate comparing the recorded settings with
   `experiments/exp-039/run_configs/qwen_prompted.json` key by key (and the question set = the NTM set). One decode,
   Colab L4, `notebooks/exp-048_metaqa_ntm_colab.ipynb` (exp-047's notebook; outputs to Drive
   `/content/drive/MyDrive/thesis-exp-048`; Drive mount skipped when already mounted; it never calls
   `runtime.unassign()`: Jahid decides when the GPU stops). The environment is the pinned venv (as exp-045/047), where
   exp-039 ran on Colab's own Python, so NTM-raw vs exp-039-raw also carries decode-environment drift (item 8a).
7. **Arms on the NTM set** (CPU, `run.sh cpu_after_gpu` on contabo, torch venv), each through the unchanged strict
   compile-execute (`configs/metaqa_compile_execute_ntm250.json` = exp-039's strict config with the gold files
   pointed at the NTM set): `raw` (exp-039 analogue); `repaired` (exp-043's frozen repair, exp-043 analogue);
   `repaired_norm` (+ exp-045's frozen normaliser, exp-045 B analogue); `exp046_t` / `exp046_r` / `exp046_tr`
   (`repaired` + exp-046's frozen T / R / TR via `--kg-eval-config metaqa_kg_eval_{t,r,tr}.json`; refused unless the
   T/R files equal exp-046's merge commit 7f9841a; = exp-046 A+T / A+R / A+TR); `oracle` (gold-like decompositions from
   the topic entity and gold answers, which are eval250's: expected to equal exp-039's oracle item for item; a check,
   descriptive). No rule of any fix is changed or written from NTM text.
8. **Primary question and family (pre-declared; ADR 0053's machinery unchanged).** For each frozen fix and hop: does
   its eval250 per-hop EM gain hold, same sign, on the NTM wording of the same items? Gain = EM(fix applied) - EM(the
   arm it is applied to), paired on the same 250 NTM items, exactly as on eval250. The eval250 reference gains are read
   by the report from the committed metrics (`configs/exp048_report.json` `fixes` = `configs/exp047_report.json`
   `fixes`, tested equal), never typed: repair +74 / +57 / +28; normaliser +7 / 0 / +1; exp-046 A+T +8 / 0 / 0, A+R
   +14 / +2 / +1, A+TR +14 / +2 / +1 (of 250).
   - **Family:** one exact two-sided McNemar test on EM per (fix, hop) whose eval250 gain is not 0, Holm over all of
     them at alpha 0.05 (ADR 0036): **12 tests** (repair x3, normaliser hops 1 and 3, T hop 1, R x3, TR x3). Normaliser
     hop 2 and T hops 2 and 3 (eval250 gain 0) are reported outside the family.
   - **Verdict per cell** (`exp047_report.build_family`, reused): *replicated* = same sign as on eval250 and Holm
     p < 0.05; *same sign, not significant*; *opposite sign or zero*. Power is stated with the result: a gain of 1-7
     items on eval250 cannot be expected to reach significance on 250 items (an exact McNemar test needs at least 6
     one-sided discordant pairs for p < 0.05 before correction), so for the normaliser and the 2/3-hop exp-046 cells the
     sign is the informative part.
9. **Secondary (descriptive, uncorrected; `scripts/exp048_report.py`).**
   - **(a) NTM vs vanilla on the same items.** Per hop (and all): exact McNemar on EM, NTM-raw vs exp-039-raw, paired
     item by item (the pre-declared comparison), with the paired-bootstrap 95% CI of the difference; the same table for
     every later stage (repaired, repaired_norm, T, R, TR, oracle) beside it. The stored eval250 per-item dumps come in
     through `run.sh vanilla_inputs` and are refused unless their sha256s (after CRLF -> LF) equal the pins in
     `configs/exp048_report.json` and they reproduce the committed eval250 EM counts per hop. The difference mixes two
     causes: the wording and the decode environment (item 6). The `unchanged` stratum (142 items whose NTM text equals
     the vanilla text after normalisation) bounds the second: on those items the prompt differs at most in case and
     whitespace, so a difference there is mostly environment drift. Read per stratum (c), not as one number.
   - **(b) T vs R (a hypothesis, not a result).** Expectation: T, built from MetaQA's train wordings, should keep less of
     its eval250 gain on paraphrases than R, which classifies the step text with an encoder and needs no exact wording.
     Reported per hop: each fix's NTM gain beside its eval250 gain (and their ratio), and exact McNemar exp046_r vs
     exp046_t on the NTM set. Caveat stated in advance: T and R act on the **decomposition steps**, not on the
     question; the decoder may rewrite a paraphrased question back into a familiar step wording, in which case T keeps
     its coverage. The test is whether it does.
   - **(c) Wording strata.** Per stratum x hop: EM of every NTM arm, EM of each vanilla arm on the same items, and every
     fix's NTM gain (a-only : b-only).
   - Levels: per arm x hop EM, any-hit, RHits@1, compiled, executed with seeded bootstrap 95% CIs (10,000, seed 42),
     beside the eval250 level of the same stage.
10. **Not in scope:** the exp-045 prompt variant (C/D) and its exp-046 arms are not re-decoded (one decode; the brief
    names exp-039's prompt). No fix is retuned on NTM.

## Disclosure

Before this ADR was committed: the NTM set was built on the laptop (manifest above), the overlap check and the wording
strata were run (question text only), and `exp048_report.check_vanilla_arm` was run once on exp-045 arm B's stored
eval250 dumps to confirm the pins and the count check (it reproduced exp-045 B's committed counts). The report's other
paths ran only on synthetic arms in `tests/test_exp048_ntm_paraphrase.py`. No decode, no compile-execute, no oracle and
no fix has been run on the NTM questions.

## Consequences

- If a fix's gains replicate on NTM, its eval250 numbers do not depend on MetaQA's template wordings; if T's do not
  while R's do, the thesis says T is wording-specific. If the pipeline's own level drops on NTM (item 9a), the drop on
  the changed strata, net of the unchanged stratum, is the measured cost of new wording for exp-039's decode.
- exp-039 strict on eval250 stays the pre-registered headline; exp-048 is a check, not a new headline.
