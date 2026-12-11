# exp-049 run note

ADR [0055](../../docs/adr/0055-exp-049-metaqa-paraphrase-aware-few-shot-pool.md). A labelled check, not a new
headline: exp-039 strict on eval250 stays the pre-registered headline; exp-048's numbers stay its own. Log row:
`experiments/log.md`, exp-049. Every number below is read from `metrics.json` / `metrics.tables.md`
(`scripts/exp049_report.py`) or, where marked, from the gitignored run outputs in `runs/exp-049/`.

**Result: negative.** Rewording the 89 few-shot exemplars into their NTM train wording does not significantly change
strict EM on the NTM paraphrases at any stage or hop (0 of 9 primary cells after Holm). It closes at most 13 of the 164
raw paraphrase-gap items, and after exp-046 R the gap gets 19 items wider. On vanilla eval250 it costs EM.

## Commits and order

1. ADR 0055, pool' builder, overlap check, retrieval preview, configs, report and pre-run log row; code commit
   **a9a734e** (the commit the notebook pins and both decodes ran from). Notebook pin commit 293c6c2; 3798011 made the
   descriptive retrieval preview unable to stop the paid decodes (pin unchanged).
2. pool' = the same 89 MetaQA train items with the NTM wording of the same train line, decompositions unchanged; 0 kept
   vanilla; 22/89 NTM texts equal vanilla, so 67 exemplars change wording; sha256 `d48b04bc…`
   (`pool_ntm_manifest.json`; ADR 0055 items 1-3). Overlap with the 750 NTM questions and their eval250 forms: 0
   (`overlap_checks.json`).
3. **Decodes** (Colab L4, 2026-12-11, both from **a9a734e**, `git.dirty` false in each run's config, re-checked on the
   laptop copies):
   - `ntm` (exp-048's NTM 750): 06:18-06:58 UTC, run `20261211_061828`, `results.json` sha256
     `535f955c8890116e841529f521a080e0678ca9d31fd17c1048234eb16a287744`.
   - `van` (eval250, vanilla check): 06:58-07:37 UTC, run `20261211_065822`, `results.json` sha256
     `31d973eeb47c1bb726058e5c4c56dee749094075d4d5446af3be941727e201ba`.
   - Both decode gates `ok`, every check true (incl. pool' read and its pinned sha256), settings diff vs exp-039
     qwen_prompted `{}`, 750 rows, 0 empty, 0 at max_new_tokens (`runs/exp-049/{ntm,van}/decode/decode_gate.json`;
     both hashes re-computed on the laptop copies: equal).
4. main (exp-048 merged as #88) merged into the branch: 46ed7cc. No decode or fix file changed.
5. **CPU steps:** `run.sh cpu_after_gpu` on contabo at **46ed7cc** (every compile-execute config records `git.commit`
   46ed7cc, `dirty` false), exit 0. Report written 07:47 UTC; committed in 054d974.

**How the decodes were executed (the only deviation).** The reviewed notebook's cells 1, 2 and 4 from PR head 46ed7cc
were `exec()`-ed inside the already-running Colab runtime with Drive mounted, instead of running the notebook top to
bottom, as for exp-048. The notebook never calls `runtime.unassign()`. The decode gates check the recorded commit,
clean tree, settings and pool' hash, and passed.

**Retrieval preview: the encoder preview ran.** `runs/exp-049/colab/retrieval_preview.json` has `masking_only: false`
and, per set and hop, prompt-identical item lists and e5 top-1 similarities (gitignored; the committed
`retrieval_preview_masking_only.json` is the pre-ADR laptop pass). With pool' the exemplar set differs on 214 / 201 /
194 of 250 NTM items per hop (order differs on 233 / 217 / 214), so nearly every NTM prompt changed. Mean top-1
similarity NTM, vanilla pool vs pool': 0.815 vs 0.819, 0.823 vs 0.830, 0.832 vs 0.838: pool' exemplars are only
marginally closer to the NTM queries. Self-exclusion fired as predicted in ADR 0055 item 4 (pool': 1 / 0 / 1 NTM items).

## Results: strict EM (counts of 250 / 750)

| arm | 1-hop | 2-hop | 3-hop | all | compiled 1/2/3 |
|---|---|---|---|---|---|
| NTM raw, pool' | 0.356 (89) | 0.380 (95) | 0.588 (147) | 0.441 (331) | 111 / 134 / 163 |
| NTM raw, vanilla pool (exp-048) | 0.308 (77) | 0.372 (93) | 0.592 (148) | 0.424 (318) | 101 / 120 / 163 |
| NTM repaired, pool' | 0.580 (145) | 0.620 (155) | 0.632 (158) | 0.611 (458) | 187 / 201 / 175 |
| NTM repaired, vanilla pool (exp-048) | 0.560 (140) | 0.584 (146) | 0.668 (167) | 0.604 (453) | 182 / 188 / 187 |
| NTM exp046_r, pool' | 0.676 (169) | 0.708 (177) | 0.704 (176) | 0.696 (522) | 236 / 235 / 212 |
| NTM exp046_r, vanilla pool (exp-048) | 0.692 (173) | 0.712 (178) | 0.760 (190) | 0.721 (541) | 243 / 238 / 228 |
| eval250 raw, pool' | 0.472 (118) | 0.460 (115) | 0.788 (197) | 0.573 (430) | 138 / 132 / 206 |
| eval250 repaired, pool' | 0.772 (193) | 0.840 (210) | 0.856 (214) | 0.823 (617) | 222 / 224 / 224 |
| eval250 exp046_r, pool' | 0.824 (206) | 0.848 (212) | 0.856 (214) | 0.843 (632) | 248 / 234 / 230 |

exp-048 rows from `experiments/exp-048/metrics.json`. Bootstrap 95% CIs, any-hit, RHits@1 and executed counts:
`metrics.tables.md`.

## Primary family (pre-declared; exact McNemar on EM, NTM + pool' vs exp-048 NTM, Holm m = 9, alpha 0.05)

| stage | hop | gain | pool'-only:exp-048-only | paired 95% CI | p | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| raw | 1 | +12 | 22:10 | [+0.004, +0.092] | 0.0501 | 0.401 | no significant difference |
| raw | 2 | +2 | 28:26 | [-0.052, +0.068] | 0.892 | 1 | no significant difference |
| raw | 3 | -1 | 22:23 | [-0.056, +0.048] | 1 | 1 | no significant difference |
| repaired | 1 | +5 | 24:19 | [-0.032, +0.072] | 0.542 | 1 | no significant difference |
| repaired | 2 | +9 | 30:21 | [-0.020, +0.092] | 0.262 | 1 | no significant difference |
| repaired | 3 | -9 | 17:26 | [-0.088, +0.016] | 0.222 | 1 | no significant difference |
| exp046_r | 1 | -4 | 24:28 | [-0.072, +0.040] | 0.678 | 1 | no significant difference |
| exp046_r | 2 | -1 | 22:23 | [-0.056, +0.048] | 1 | 1 | no significant difference |
| exp046_r | 3 | -14 | 13:27 | [-0.104, -0.008] | 0.0385 | 0.346 | no significant difference |

Gains in items of 250. **0 of 9 cells significant.** Directions: raw +12 / +2 / -1, repaired +5 / +9 / -9, exp046_r
-4 / -1 / -14. Two cells reach about 0.05 uncorrected and neither survives Holm: raw 1-hop +12 (p 0.0501; its paired
bootstrap CI just excludes 0) and exp046_r 3-hop -14 (p 0.0385; CI excludes 0). They point in opposite directions.
Pooled over 750 (descriptive): raw +13, repaired +5, exp046_r -19.

## Secondary (descriptive, uncorrected)

**(a) Paraphrase gap closed** (gap = EM eval250 vanilla pool - EM NTM vanilla pool; closed = EM NTM pool' - EM NTM
vanilla pool; counts):

| stage | gap 1/2/3/all | closed 1/2/3/all |
|---|---|---|
| raw | 45 / 64 / 55 / 164 | +12 / +2 / -1 / +13 (7.9%) |
| repaired | 56 / 68 / 64 / 188 | +5 / +9 / -9 / +5 (2.7%) |
| exp046_r | 37 / 38 / 42 / 117 | -4 / -1 / -14 / -19 (gap widens to 136) |

The gap carries exp-039's decode environment (Colab's own Python vs the pinned venv), so the share is a description.

**(b) Vanilla check** (eval250 + pool' vs the stored eval250 arm of the same stage; confounded by the decode
environment, ADR 0055 items 5 and 7a):

| stage | 1-hop | 2-hop | 3-hop | all (pool'-only:stored-only, p) |
|---|---|---|---|---|
| raw (vs exp-039) | -4 | **-42** (18:60, p 2.0e-06) | -6 | -52/750, 0.573 vs 0.643 (49:101, p 2.6e-05) |
| repaired (vs exp-043) | -3 | -4 | -17 (8:25, p 0.0046) | -24/750, 0.823 vs 0.855 (39:63, p 0.022) |
| exp046_r (vs exp-046 A+R) | -4 | -4 | -18 (8:26, p 0.0029) | -26/750, 0.843 vs 0.877 (33:59, p 0.0088) |

Every cell is negative. The raw loss is mostly 2-hop: pool' compiles 132 of 250 2-hop eval250 decodes against exp-039
qwen_prompted's 168 (0.672 in `experiments/exp-039/notes.md`); the repair recovers most of that (repaired 2-hop -4),
and what remains after the fixes is a 3-hop loss (-17 / -18).

**(c) Wording strata** of exp-048 (EM counts on NTM, pool' / vanilla pool, all hops):

| stratum (n) | raw | repaired | exp046_r |
|---|---|---|---|
| unchanged (142) | 65 / 72 (-7) | 114 / 114 (0) | 116 / 116 (0) |
| changed, train wording (27) | 12 / 15 (-3) | 20 / 23 (-3) | 20 / 23 (-3) |
| changed, new wording (581) | 254 / 231 (+23) | 324 / 316 (+8) | 386 / 402 (-16) |

The raw gain is all in the new-wording stratum (+11 / +10 / +2 per hop), partly offset in the other two. After R it
turns into a loss in the same stratum, mostly 3-hop (-13). Per-hop strata: `metrics.tables.md`.

**(d) Decode-reproducibility control** (raw stage, items whose whole prompt is identical under both pools, from the
retrieval preview): NTM 0 / 6 / 10 items, discordant 0:0; eval250 0 / 13 / 13 items, discordant 0:0 against exp-039.

## Reading

- **Matching the exemplars' wording does not fix the decoder's paraphrase loss.** No primary cell is significant; the
  raw stage moves +13 of 750 (gap closed 13 of 164), and the strongest stage, exp046_r, moves -19, so the gap there
  widens from 117 to 136. The ADR's consequence clause applies: the paraphrase loss is not, in any measurable part, a
  few-shot wording mismatch that this train-only change repairs.
- **What pool' adds at raw does not carry through R.** At 1 hop raw gains +12 with pool' but exp046_r is -4. Item
  level (ad hoc, on contabo from the `answer_details.json` dumps of both runs, not part of the report): of the 22 / 28
  / 22 raw items EM only with pool', 10 / 15 / 12 were already EM at exp-048's exp046_r, so about half of the raw gain
  is something R already recovers; meanwhile R loses other items with pool' (24:28, 22:23, 13:27). At 3 hops raw is flat
  (163 compiled either way) but the pool' decodes are less repairable: repaired compiles 175 vs 187 and R 212 vs 228,
  giving -9 and -14. A plausible cause (not tested here) is that NTM exemplars pair noisier question wording with the
  same decompositions, which shifts the decoder's step wording on long chains away from what the repair and R handle.
- **Variance: the decode is reproducible, the prompt change is not neutral.** On the 16 NTM items whose prompt is
  byte-for-byte the same under both pools the raw decode gives 0 discordant pairs, and on the 26 such eval250 items
  0 against exp-039, decoded on Colab's own Python. So greedy decoding is reproducible here and environment drift did
  not flip any of those items (a small sample: it bounds drift, it does not prove it is zero). Exemplar changes,
  though, flip many items both ways: 22:10, 28:26, 22:23 at raw. The unchanged stratum shows it too: on the 142 items
  whose question text did not change, raw is 65 vs 72. These items are not prompt-identical (their exemplars changed,
  and only 16 of them are prompt-identical), so the -7 is the effect of the exemplar change on unchanged questions,
  not drift. This puts differences of a few items per hop inside the noise a prompt change produces; the two cells
  near p 0.05 sit at that level and point in opposite directions.
- **On vanilla wording pool' hurts** (raw -52 of 750, 2-hop -42; -24 / -26 after the fixes). The ADR declared this
  comparison confounded by the decode environment. The control (0:0 on 26 prompt-identical eval250 items) and
  exp-048's unchanged stratum (raw 72 vs 71) both suggest the environment explains little of a 52-item drop, but that
  is a reading of small samples, not a measured bound on the whole set.
- **For the thesis:** the paraphrase loss lives in how the decoder maps reworded questions to steps, and rewording its
  exemplars does not move it. The learned relation classifier (exp-046 R; replicated and growing on NTM in exp-048) is
  still the effective lever: in exp-048 its paraphrase gap was 117 items against raw's 164 (47 smaller), while pool'
  closes 13 at raw and widens R's gap by 19.

## Honest limits

- **NTM exemplars carry machine-translation artefacts.** pool' keeps NTM text as is: e.g. doubled articles before
  titles that start with "The" (4 of 89 pool' questions, e.g. "The The Outsiders film was headed by whom"; counted
  on the pool' file on contabo, sha256 `d48b04bc…`), and some train lines lose the relation word (ADR 0055 item 3:
  a 2-hop NTM line reads "with [person]"). A cleaner paraphrased pool might behave differently; this one was
  pre-declared as the one-factor change.
- **One pool design.** Same 89 items, same decompositions, k = 3, same retriever. A re-drawn or larger paraphrased
  pool, or mixed vanilla + NTM exemplars, was not tested.
- **4-bit greedy decode of one model** (Qwen3.5-9B, NF4), as in exp-039 / exp-048; other decoders or sampling were not
  tested.
- **Power.** The smallest Holm threshold is 0.0056; with the observed two-way discordance (13-30 per cell) only a
  large one-sided shift could reach it. The stages share one decode, so the family is conservative.
- **The vanilla check and the gap are confounded** by the decode environment (exp-039 on Colab's own Python); the
  reproducibility control bounds this on 26 items only.
- **One kind of paraphrase** (NTM machine round-trip translation), third-party copy, sha256-pinned (ADR 0054 item 1).
- The decodes were run by `exec()`-ing reviewed notebook cells in a running runtime (above); the gates passed.

## Tests

See the PR description for the full-suite run at the head that adds this note.
