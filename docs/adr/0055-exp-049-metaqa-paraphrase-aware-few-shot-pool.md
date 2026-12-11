# 0055 — exp-049: MetaQA paraphrase-aware few-shot pool — the same 89 train items in their NTM train wording

- **Status:** accepted (Jahid, 2026-12-11, relayed by the lead session: new experiments of the assistant's design and
  paid Colab L4 decodes authorised for tonight; two decodes acceptable). Design, tests and family are the
  implementer's (ml-engineer), his to reverse. Written and committed **before any decode with pool' and before any
  compile-execute of a pool' decode**. The primary question, the metrics and the Holm family below are fixed at this
  commit.
- **Amends** nothing. ADR [0054](./0054-exp-048-metaqa-ntm-paraphrase-check.md) (exp-048: the NTM set, its decode, its
  arms) stays in force; exp-049 reuses its set and machinery and changes one thing, the few-shot pool.
- **Context:** on MetaQA's NTM paraphrases of eval250 (exp-048), raw strict EM falls from 482/750 (0.643, exp-039 on
  eval250) to 318/750 (0.424) on the same items; most of the loss is in the decoder's decompositions (the frozen
  compiler fixes recover part of it downstream). The decoder's few-shot exemplars come from an 89-item pool retrieved
  by e5-small similarity over KB-masked text (k = 3), and every pool question is in vanilla MetaQA wording. Question:
  **does a train-only, paraphrase-aware pool close part of the paraphrase gap?**

## Implementer's decisions

1. **Pool provenance: MetaQA TRAIN, traced line by line.** The pool (`few_shot/few_shot_decompositions.json`, 27 / 31 /
   31 items per hop) was already shown to be MetaQA train questions (exp-045, `experiments/exp-045/exemplar_provenance.json`:
   89/89 in the pinned vanilla `qa_train.txt`, 0 in test). Here each item is traced to its exact train line: for every
   item, exactly **one** vanilla train line of its hop has the pool question as its text (brackets removed, exact
   string; 89/89, no duplicates). The stored `masked` field is that line with its bracketed topic replaced by the
   item's placeholder (`[MOVIE]` / `[PERSON]`) on 89/89 items, so the masking construction is known, not guessed.
2. **NTM train files and their alignment (verified before any decode, on every line).** `{hop}-hop/ntm/qa_train.txt`
   from the same pinned third-party commit exp-048 took `qa_test.txt` from (`000Justin000/agnav` @ `193d31cc`; ADR 0054
   item 1 gives why that copy is accepted); sha256 `ae5afd9b...` / `0da96f08...` / `15fe3a02...`
   (`configs/metaqa_pool_ntm_train.json` holds the full hashes). The same commit's vanilla `qa_train.txt` files are
   byte-identical to the pinned mirror's (sha256 `bd2ab48b...` / `f141e24f...` / `5760a90c...`, checked 2026-12-11).
   **Alignment: yes, line for line.** Same line counts (96,106 / 118,980 / 114,196), and on **all 329,282 train lines**
   each line holds exactly one bracketed entity, the NTM line's topic equals the vanilla one and its answer field is
   unchanged. NTM text equals vanilla text (normalised) on 13,875 / 27,472 / 21,105 lines. The builder re-checks all of
   this on every run and refuses on any difference.
3. **pool' = the same 89 items, NTM question, unchanged decomposition** (`scripts/build_metaqa_ntm_pool.py`). For each
   item: `question` = the NTM line of the same train line (brackets removed, stripped; NTM's own artefacts such as
   `&apos;` and doubled spaces are kept, exactly as the NTM eval questions keep them); `masked` = the NTM line with its
   bracketed topic replaced by the **same placeholder** (the construction of item 1; retrieval embeddings are computed
   over this field, as for the vanilla pool); `decomposition` = **unchanged**. The only entity string in a MetaQA
   decomposition is the line's topic entity (one bracket per line); it appears in the gold decomposition and in the NTM
   question text on **89/89** items. An item that could not be traced to exactly one NTM wording, or whose entity is
   missing from its NTM text, would keep its vanilla item and be counted with its reason (`kept_vanilla`): **0** such
   items. Result: 89/89 items in NTM wording; their NTM text equals the vanilla text (normalised) on **22** (7 / 6 / 9
   per hop), so 67 exemplars change wording. pool' is written to the data folder, never into git (sha256 `d48b04bc...`,
   pinned in the config; rebuilt on Colab and contabo from the pinned files and refused unless equal). The committed
   `experiments/exp-049/pool_ntm_manifest.json` holds train line indices, question / masked / decomposition sha256s
   and counts, no text.
   - Why this design and not a re-drawn pool: it changes exactly one factor, the wording of the exemplar questions.
     Same items, same decompositions, same hop mix, same masking construction, same retrieval code. A re-drawn pool
     (new train items with NTM wording) would also change which relations and decompositions the model sees.
   - Expected mechanism, stated as a hypothesis: the exemplar now pairs a paraphrased question with a decomposition in
     canonical MetaQA step wording, which is what the strict compiler parses, and similarity retrieval may pick
     exemplars closer to the NTM query's wording. No direction is asserted: pool' could also hurt, since some NTM
     train lines lose the relation word (e.g. a 2-hop NTM line reads "with [person]").
4. **Pool–eval overlap: 0** (`scripts/exp049_overlap_check.py` -> `experiments/exp-049/overlap_checks.json`; run by
   `run.sh` before the smoke and each decode). After `prompt_variants.normalize_question`: pool' vs the 750 NTM
   questions 0, pool' vs their 750 vanilla (eval250) forms 0, vanilla pool vs both 0; pool' vs the full vanilla and NTM
   test splits 0 (reported). pool' holds the vanilla pool's items, hop for hop, with identical decompositions (asserted).
   Self-exclusion by masked text (the decoder drops an exemplar whose `masked` equals the masked query) can fire on
   at most 1 / 0 / 1 NTM items with pool' (0 / 0 / 1 with the vanilla pool), from the masking-only pass of
   `scripts/exp049_retrieval_preview.py` on the laptop: negligible.
5. **Arms: two decodes, each = exp-039's qwen_prompted with ONE change, the pool.**
   - **ntm** (primary): the exp-048 NTM set, `configs/decomposer_metaqa_ntm250_poolntm.json` = exp-048's decode config
     with `few_shot_pool_key` -> pool' (tested: the only differing key).
   - **van** (vanilla check, secondary): vanilla eval250, `configs/decomposer_metaqa_eval250_poolntm.json` = exp-039's
     decode config with the same one change (tested). Decided on cost: one more ~41-46 min L4 decode is within the
     two decodes authorised tonight, and without it a pool' gain on NTM could not be told apart from a pool' that
     simply harms original wording. The notebook can skip it (`EXP049_RUN_VAN=0`) if time runs short; the primary does
     not depend on it.
   - **The gate allows only the pool difference.** `run.sh` refuses (exit 3) unless the decoder, its prompts, the
     masker, the vanilla pool, the two vanilla-pool decode configs and `requirements.txt` are byte-identical to
     exp-048's decode commit `185eb0d` (`DECODER_FILES`). The query masker is built from the unchanged
     `configs/masking.json`, whose corpus still names the vanilla pool file, so query masking is exactly exp-048's.
     Each decode gate checks the recorded settings against `experiments/exp-039/run_configs/qwen_prompted.json` key by
     key (as exp-048's), the question set, that the run read the pool' config, and that pool' on disk has the pinned
     sha256. Free VRAM >= 10 GiB before launch; a 6-question NTM smoke that must stay on the similarity path.
   - **Environment:** both decodes run in the pinned venv on an L4, as exp-048's did. The notebook reuses exp-048's
     venv dir (`/content/venv313_exp048`) when it still exists on the runtime **and** `requirements.txt` is
     byte-identical to the one it was built from (LF sha256 `15fe504c...` = `requirements.txt` at `185eb0d`; it is, the
     file is unchanged since): same pins, so a rebuild would only spend paid time. Otherwise it builds
     `/content/venv313_exp049` from the same pins. The version probe (python, torch, transformers, bitsandbytes,
     accelerate, huggingface_hub, sentence-transformers) runs either way and refuses on drift. So the primary
     comparison (ntm vs exp-048) has no environment difference by construction; van vs exp-039 does (exp-039 decoded
     on Colab's own Python; ADR 0054 item 6).
   - **Downstream stages, frozen and identical for both decodes** (CPU, contabo torch venv, `run.sh cpu_after_gpu`):
     `raw` (strict compile-execute, exp-039 / exp-048 analogue), `repaired` (exp-043's frozen repair, ADR 0049),
     `exp046_r` (repaired + exp-046's frozen R via `--kg-eval-config metaqa_kg_eval_r.json`; refused unless the R files
     equal exp-046's merge commit `7f9841a`). T, TR and the normaliser are not re-run: the brief names repaired and R,
     and R was exp-048's best NTM stage (541/750).
6. **Primary question and family (pre-declared).** For each stage s in {raw, repaired, exp046_r} and hop h in {1, 2, 3}:
   exact two-sided McNemar test on EM, **NTM + pool' vs exp-048 NTM (vanilla pool) at stage s**, paired item by item on
   the same 250 NTM items. **Holm over the 9 tests at alpha 0.05** (ADR 0036). Baselines = exp-048's stored per-item
   dumps (`runs/exp-048/{raw,repaired,exp046_r}/ce/analysis` on contabo), copied by `run.sh baseline_inputs` and refused
   unless their sha256s (CRLF -> LF) equal the pins in `configs/exp049_report.json` and they reproduce exp-048's
   committed per-hop EM counts (raw 77 / 93 / 148, repaired 140 / 146 / 167, exp046_r 173 / 178 / 190).
   - Verdict per cell: **pool' higher** / **pool' lower** (Holm p < 0.05, by the sign of the paired difference), else
     **no significant difference**. The paired bootstrap 95% CI of the difference is reported beside each test.
   - Power, stated in advance: the smallest Holm threshold is 0.05 / 9 = 0.0056; an exact two-sided McNemar test reaches
     it only with at least 9 discordant pairs all in one direction (more when discordance runs both ways). The three
     stages are not independent (repaired and R are applied to the same decode), so the family is conservative.
7. **Secondary (descriptive, uncorrected; `scripts/exp049_report.py`).**
   - **(a) Vanilla check.** Per stage x hop: eval250 + pool' vs the stored eval250 arm of the same stage (exp-039 raw,
     exp-043 repaired, exp-046 A+R; the dumps exp-048 already pinned, `configs/exp048_report.json` `vanilla_arms`,
     tested equal), exact McNemar and paired bootstrap CI. Confounded by the decode environment (item 5).
   - **(b) Paraphrase gap closed.** Per stage x hop, counts: gap = EM(eval250, vanilla pool) - EM(NTM, vanilla pool);
     closed = EM(NTM, pool') - EM(NTM, vanilla pool); and their ratio. The gap carries the environment difference of
     item 5, so the ratio is a description, not a measured share.
   - **(c) Wording strata** of exp-048 (`experiments/exp-048/wording_strata.json`, fixed before exp-048's decode):
     per stratum x hop, EM counts of pool' and exp-048 on NTM, and the pool' gain split.
   - **(d) Decode-reproducibility control.** `scripts/exp049_retrieval_preview.py` (Colab, before the decodes) replays
     the decoder's few-shot selection with both pools and lists the items whose whole prompt is identical under both
     (the same 3 exemplar texts in the same order; possible only through the 22 unchanged pool items). On those items
     the raw arm's discordant pairs against its baseline measure decode non-reproducibility (ntm: same environment as
     exp-048, expected 0 if the greedy decode is reproducible) and environment drift (van vs exp-039). It also reports
     how many items get different exemplars with pool' at all, which bounds where an effect can come from.
   - Levels: per arm x hop EM, any-hit, RHits@1, compiled, executed with seeded bootstrap 95% CIs (10,000, seed 42).
8. **Not in scope:** no new pool items, no change to the decompositions, the prompt, k, the retriever or the masker;
   no fix is retuned; the exp-045 prompt variant is not decoded.

## Disclosure

Before this ADR was committed, on the laptop: pool' was built and its manifest written (counts above), the overlap
check run, and the masking-only pass of the retrieval preview run (question and pool text only). The report ran only
on synthetic arms in `tests/test_exp049_ntm_pool.py`. On contabo at commit `0e619bd`: `run.sh eval_set` rebuilt
eval250, the NTM set and pool' from the downloaded pinned files, each identical to its committed manifest (pool' sha256
`d48b04bc...`, the laptop's), with 0 overlap; `run.sh baseline_inputs` copied the six baselines; and one plumbing run of
`scripts/exp049_report.py` with **exp-048's own NTM arms standing in for the pool' arms** (output to /tmp, not
committed) passed every baseline pin and committed-count check and gave 0 discordant pairs in all 9 cells, as it must.
No decode with pool' and no compile-execute of a pool' decode has been run.

## Consequences

- If pool' raises NTM EM at some stage (Holm), the paraphrase loss is partly a few-shot wording mismatch that a
  train-only change of exemplar wording repairs; the vanilla check says whether it costs anything on original
  wording. If nothing moves, the loss is not in the exemplars' wording, and the thesis says so.
- exp-039 strict on eval250 stays the pre-registered headline; exp-049, like exp-048, is a labelled check.
