# 0046 — exp-040: query masking re-run on the v2 pipeline, the rebuilt artifact, and the typed comparator

- **Status:** accepted. The lead decided on 2026-11-27, under Jahid's grant of full authority over
  technical choices. The items are the implementer's conventions under that brief, and Jahid may
  reverse them.
- **Date:** 2026-11-27.
- **Context:** The thesis states that typed masking beats uniform masking, which beats raw. That
  ordering comes from v1 (ADR 0001 prior work) and was never re-run in v2. None of its 15 tests
  survives Holm (`docs/analysis/2026-08-20-v1-masking-and-retrieval-significance.json`;
  writing audit, item M1 and section (d), rank 1). Every v2 arm since exp-014 retrieves exemplars
  in typed mode (ADR 0006 item 4). Whether masking is the right default was carried as an open
  supervisor question (ADR 0018). exp-040 measures the three modes under the current fixed method.

## Decision

1. **One factor moves: `--retrieval-mode` (raw / uniform / typed).** Everything else is exp-020's
   command: Mistral-7B 4-bit unguided, the size2000_imbalanced pool, e5-small-v2 top-20 followed by
   the cross-encoder top-5, the pinned 600, greedy decoding with seed 42. Masking only selects which
   exemplars are retrieved. The prompt shows raw text in every arm. No pipeline code changes:
   `--retrieval-mode` and the `<mode>_top_k` artifact schema already exist.
2. **The raw and uniform lists require a rebuilt artifact.** exp-014 built with `--mode typed`, so
   its file holds only `typed_top_k`. The notebook runs exp-014's own commands with `--mode all`
   and `--no-cache` on CPU. The cache is skipped so the build depends only on the pinned pool and
   not on a cache keyed by another machine's path. The artifact's sha256 is pinned on Drive at
   the first build, and every later step refuses any other file.
3. **The typed arm is a same-machine re-run of exp-020** (ADR 0043 item 7 convention), and the
   stored exp-020 serves as the hardware control. The rule below is declared before the run:
   - **Rebuild reproduces exp-014's typed exemplars for 600/600 queries** (ordered pool ids): the
     re-run is the typed arm. Its prompts are byte-identical to typed mode on the rebuilt
     artifact.
   - **Otherwise:** `typed_rebuilt` runs, and it becomes the typed side of the primary pairs, so
     all three arms share one build.
4. **Primary contrasts and Holm families, fixed before any run:** typed − uniform and typed − raw,
   scored on the 7 report-card terms.
   - F1 is the overall family (14 tests).
   - F2 is the per-hop family (42 tests).
   - uniform − raw and the hardware control are reported uncorrected and belong to no family.
   - No direction is pre-declared. A claim that masking helps is made only for cells that survive
     Holm.
5. **Canary and output health.** Before each full decode, a 20-question canary runs. The same
   gate then checks the full 600. Its thresholds (≤ 1% empty, ≤ 5% at `max_new_tokens`) are
   arbitrary, set to catch a broken run, and stated as arbitrary in `config.json`.

## Consequences

- If F1/F2 support it, the thesis can state the masking result as a v2 measurement. If not, it
  says the v1 ordering is not reproduced or not distinguishable (ADR 0036 item 4). The v1 numbers
  remain prior work either way.
- The rebuilt artifact is a new input. Its sha256 is recorded in `compare_metrics.json` and in
  every arm's run snapshot.

## Alternatives considered

- **Reuse the stored exp-020 as the typed arm.** Rejected: GPU and library differences could
  then pass for a masking effect (exp-037's finding, ADR 0043 item 7).
- **Run the typed arm on the rebuilt artifact unconditionally.** Rejected as the default because
  it costs one more decode. When the rebuild reproduces exp-014's typed exemplars, the two typed
  runs see identical prompts. The rule in item 3 covers the case where it does not.
- **Rebuild on GPU for speed.** Rejected: exp-014 ran on CPU, and a different device could reorder
  near-ties, which would undermine the identity check.

## Amendment, 2026-12-09 (Jahid) — 50 questions per hop instead of the pinned 600

Jahid, in session on 2026-12-09: exp-040 must **not** decode the full pinned 600. It uses 50
questions from each hop (150 in all) to save GPU time. This is his decision on the evaluation set,
taken before exp-040 produced any number: one attempt was stopped during the CPU retrieval stage,
and no decode had started. Items 1, 3, 4 and 5 change as follows. Everything else stands.

1. **A fixed, seeded, committed subset.** `experiments/exp-040/subset_50perhop.json` lists 50 ids
   per hop, drawn once from the ADR 0007 pinned 600 by `experiments/exp-040/subset.py draw`. For
   each hop 2/3/4 it runs `random.Random(42).sample(sorted pinned ids of that hop, 50)` with a fresh
   generator per hop. The ids come from the exp-014 artifact (sha256 `3f95c7dc…fdb0`, exp-020's
   input). The manifest records the ids and their sha256 (`6f106eb6…12e3`). A dry run of
   `run_decomposer.py` on the filtered file loaded 150 rows (50/50/50) with 0 ids outside the
   ADR 0007 files. Stratification is by hop only. The 3-hop and 4-hop sub-types (`3hop1`/`3hop2`,
   `4hop1..3`) fall where the draw puts them.
2. **Every arm reads the same 150.** That covers typed_rerun, raw, uniform and typed_rebuilt if it
   runs. `run.sh` filters each arm's retrieval file to the manifest ids with `subset.py filter`.
   The filter copies the input's lines byte for byte, keeps input order, and refuses unless exactly
   the 150 ids come out. An existing subset file is never rewritten, so a resumed decode reads the
   same bytes. Each arm decodes its filtered file with `--allow-unpinned-eval-set`, and the runner
   records `evaluation_set.pinned=false`. That flag is expected for every exp-040 arm. It adds
   nothing to the prompt. `--sample-size` is not used, because with `--retrieval-input` it keeps
   the first N rows, which are all 2-hop. The exp-014 subset file's sha256 (`15386875…1490`,
   computed on the laptop) is checked by `run.sh`.
3. **Unchanged:** the retrieval build (exp-014's command over the pinned 600) and its checks;
   every decode flag except the input file and `--allow-unpinned-eval-set`; the evaluator; the
   Holm families' members and sizes (F1 14 tests at n = 150; F2 42 tests at n = 50 per hop,
   above `min_items_for_significance_claim` = 30).
4. **Items 3 and 5 restated on the subset.** The typed-comparator rule reads typed exemplar
   identity over the 150 subset ids (`check.json typed_identity_subset`): 150/150 → typed_rerun,
   otherwise typed_rebuilt. The hardware control compares typed_rerun with stored exp-020
   *restricted to the same 150 ids* ("reproduced" iff 150/150 strings identical). The stored
   exp-020 per-item file is restricted the same way in every pair. The output-health gate expects
   150 rows. At 150 rows the 1% ceiling allows 1 empty row and the 5% ceiling allows 7 rows at
   `max_new_tokens`. The canary keeps 20 rows: the first 20 of each arm's subset file, all 2-hop.
5. **Consequence: power.** With 50 questions per hop, McNemar can detect only large effects. The
   following is an **ESTIMATE**, not an exp-040 measurement (`experiments/exp-040/power_estimate.py`
   → `power_estimate.json`). It treats stored exp-020 against the eight exp-034 pool-size arms
   (size3000..size10000) as an analog: same model, prompt and decoding, with only the retrieved
   exemplars changed. That masking moves exemplars about as much as a pool-size change is an
   assumption. Median per-item discordance overall in the analog: break EM 3%, hop-count EM 33%,
   under-decomposition 18%, over-decomposition 27%. Smallest true difference detectable with 80%
   power, two-sided:

   | stratum | test level | break EM | hop-count EM | under | over | SARI | GED | chain validity |
   |---|---|---|---|---|---|---|---|---|
   | overall, n = 150 | 0.05 uncorrected | not reachable | 14 pts | 10 pts | 12.5 pts | 0.030 | 0.049 | 0.048 |
   | overall, n = 150 | Holm 1st step (0.05/14) | not reachable | 18 pts | 13 pts | 16 pts | 0.041 | 0.066 | 0.065 |
   | per hop, n = 50 | 0.05 uncorrected | not reachable | 21–25 pts | 20 pts (hop 2: n.r.) | 20–21 pts | 0.04–0.06 | 0.08–0.09 | 0.06–0.10 |
   | per hop, n = 50 | Holm 1st step (0.05/42) | not reachable | 31–33 pts (hop 2: n.r.) | not reachable | not reachable | 0.06–0.09 | 0.12–0.13 | 0.09–0.15 |

   For the dropped 600-question design the same estimate gives about half these values. Examples:
   overall hop-count EM 7 pts uncorrected / 9 pts at Holm, and break EM 2.5 / 3 pts. "Not
   reachable" means too few discordant pairs are expected at that n. Even if every discordant pair
   favoured one arm, power would stay below 80%. Break EM changes on about 3% of items between such
   arms, which is roughly 5 discordant pairs in 150. The practical reading: F2 (per hop) can flag
   only differences of about a third of the questions on the binary terms. F1 can flag
   differences of about 13–18 points. A non-significant cell is "not distinguishable at this
   power" (item 4 wording, ADR 0036 item 4), never evidence of no effect. The README and log row
   must say the evaluation set is the 150-id subset, so that no exp-040 number is set beside a
   pinned-600 number as if the sets were the same.
6. **GPU time (ESTIMATE):** each decode is a quarter of the 600-row figure (A100 8–12 min, L4
   23–38 min). Setup, the retrieval build and the canaries are unchanged, so the three-arm total
   falls to about 1.0–1.8 h (A100) and 1.75–3.1 h (L4), from 2.3–3.4 h and 5.1–8.6 h.
7. **A clean start on Drive.** The notebook now writes to `MyDrive/thesis-exp-040-subset150`
   (`EXP040_DRIVE_OUT` overrides it), so nothing from the stopped attempt in
   `MyDrive/thesis-exp-040` is read. That attempt's `launch_sha.txt` pins an older commit.
   `EXP040_COMMIT` / `EXP040_BRANCH` let a headless launch run a commit that is not the head of
   `main`.
8. **A defect fixed on the way:** `check_retrieval.py` counted hops by splitting ids on `hop__`.
   The pinned 3- and 4-hop ids are `3hop1__…`, `4hop2__…` and so on, so the check would have
   counted them under no hop at all and refused the rebuilt artifact. It now parses the leading
   digits. The test fixtures use the real prefixes.
