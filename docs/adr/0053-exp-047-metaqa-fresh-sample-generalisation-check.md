# 0053 — exp-047: MetaQA generalisation check — the frozen fixes on a fresh 250/hop sample disjoint from eval250

- **Status:** accepted (Jahid, 2026-12-11, relayed by the lead session; the check and one paid Colab L4
  decode approved). How the sample is drawn and tested is the implementer's (ml-engineer), his to reverse.
  Written and committed **before the fresh-set decode and before any fix has been run on the fresh set**.
  The primary question, the metrics and the Holm family below are fixed at this commit.
- **Amends** nothing. ADR [0045](./0045-metaqa-direct-kg-evaluation-eval-set-and-metric-mapping.md)
  (eval250, strict compile-execute, metric mapping), [0049](./0049-exp-043-post-hoc-mechanical-compile-repair-of-exp-039.md)
  (exp-043 repair) and [0051](./0051-exp-045-metaqa-1hop-prompt-variant-and-entity-normaliser.md)
  (exp-045 normaliser) stay in force. exp-047 is a labelled check beside them.
- **Context:** every MetaQA result so far (exp-039, exp-043, exp-045) is on the same 750-question
  eval250 sample, and the post-hoc fixes were written while reading it: exp-043's repair rules and
  exp-045's normaliser rules from failure text of its dev third (`experiments/exp-043/dev_split.json`),
  with held-out gains smaller than dev gains (exp-045 notes: normaliser B - A dev +6/249, held-out
  +2/501). exp-046's compiler fixes (ADR 0052, reserved) are measured on the same 750. A held-out third
  of the same sample protects against fitting the rules to the dev items but not against fitting the
  whole design to that sample's question mix. A fresh sample of the same test split tests that.

## Decided by Jahid (2026-12-11)

1. A fresh 250/hop sample of the official vanilla MetaQA test split, disjoint from eval250, decoded
   once with exp-039's exact `qwen_prompted` settings on Colab (one paid L4 run), then the frozen
   fixes applied on CPU.

## Implementer's decisions

2. **The fresh set** (`configs/metaqa_eval_set_fresh250.json`, `scripts/build_metaqa_eval_set.py`):
   - the same three pinned `qa_test.txt` files (mirror revision f8385409, sha256s in
     `configs/metaqa_eval_set.json`), the same repeated-text exclusion (10 lines at 1 hop), the same
     seeded `rng.sample` per hop in hop order, n = 250 per hop;
   - **seed 47** (the experiment number), fixed in the config before the draw;
   - new optional config key `exclude_manifest` = exp-039's committed manifest. The builder re-reads
     those 750 lines from the source, checks them against the manifest's question sha256s, and drops
     from the eligible pool every line that is one of them (same hop) or whose normalised question text
     (brackets removed, case and whitespace folded: `prompt_variants.normalize_question`) equals one of
     their texts (any hop). It then asserts the drawn set shares 0 lines and 0 normalised texts with
     eval250. Without the key the builder is unchanged: a test re-draws exp-039's manifest with it.
   - Committed: `experiments/exp-047/eval_set_manifest.json` (line indices + question sha256s, no
     text). Recorded counts: 250 lines removed per hop by the exclusion; overlap with eval250 0 lines
     per hop, 0 question texts; 750 distinct questions. Overlap with the v1 legacy set (first 100 lines
     of each file): 2 / 2 / 1 lines. That set was used in exp-039 Phase A to check the executor on
     gold-like decompositions, not to write any of the fixes tested here.
3. **Few-shot pool.** exp-039's decode retrieves exemplars from `few_shot/few_shot_decompositions.json`
   (89 questions, all MetaQA train: ADR 0051 item 3). exp-039's decode config has no `prompt_variant`
   block, so the decoder's own pool-overlap assertion does not run on this path.
   `scripts/exp047_overlap_check.py` is that assertion: 0 pool questions equal a fresh question after
   normalisation; it also re-checks the fresh set against eval250 (manifests: lines and question
   hashes; and the texts, where the eval250 files exist). `experiments/exp-047/run.sh` runs it after
   building the set and again before the smoke and the decode, and refuses on any overlap. Laptop
   result: `experiments/exp-047/overlap_checks.json` (all 0).
4. **The decode = exp-039's qwen_prompted, one change.** `run_decomposer.py --model qwen3_5_9b --config
   decomposer_metaqa_fresh250.json --seed 42 --quantization 4bit`. The config is
   `decomposer_metaqa_eval250.json` with `questions_template_key` pointed at `metaqa/fresh250` and no
   other non-comment key changed (tested). Unguided, original `prompt_unguided.md` (sha256 `473221aa...`),
   e5-small similarity few-shot, k = 3, greedy, max_new_tokens 256: **not** the exp-045 prompt variant.
   The decode gate compares the run's recorded settings with exp-039's snapshot
   (`experiments/exp-039/run_configs/qwen_prompted.json`) key by key and refuses on any difference.
   One decode only, Colab L4, `notebooks/exp-047_metaqa_fresh_colab.ipynb` (the exp-045 notebook's
   environment and safeguards). As in ADR 0051, the environment is the pinned venv and the hub
   revision is recorded, where exp-039 ran on Colab's own Python. So the raw arm is the exp-039
   analogue on new questions, not a re-run of exp-039. The fix gains below are paired within this one
   decode, so decode drift does not enter them.
5. **Arms on the fresh set (CPU, `run.sh cpu_after_gpu`)**, every one through the unchanged strict
   compile-execute (`configs/metaqa_compile_execute_fresh250.json` = exp-039's strict config with the
   gold files pointed at the fresh set):
   - `raw`: the decode as stored (= exp-039 analogue);
   - `repaired`: exp-043's frozen repair (`scripts/exp043_repair_predictions.py`, rules frozen at
     0025a42) of `raw`'s non-executed items (= exp-043 analogue);
   - `repaired_norm`: `repaired` + exp-045's frozen entity normaliser
     (`configs/metaqa_compile_execute_fresh250_entnorm.json` -> `configs/metaqa_entity_normaliser.json`,
     sha256 `261c7aad...` on an LF checkout) (= exp-045 arm B analogue);
   - `exp046`: exp-046's frozen compiler fixes, filled in by the lead once exp-046 merges (item 6);
   - `oracle`: gold-like decompositions (`scripts/metaqa_gold_path_check.py`), the fresh set's KB
     ceiling. Descriptive only.
6. **Primary question and family (pre-declared).** For each frozen fix and each hop: does the fix's
   per-hop EM gain on eval250 replicate on the fresh set with the same sign? A fix's gain is EM(fix
   applied) - EM(the arm it is applied to), paired on the same 250 fresh items, exactly as on eval250.
   The eval250 gains are read by the report from the committed metrics files
   (`configs/exp047_report.json`), never typed: repair (exp-043 qwen_prompted after - before) +74 / +57
   / +28 of 250; normaliser (exp-045 B - A) +7 / 0 / +1 of 250.
   - **Family:** one exact McNemar test (two-sided) on EM per (fix, hop) whose eval250 gain is not 0,
     Holm over all of them at alpha 0.05 (ADR 0036). Now: repair x 3 hops + normaliser at hops 1 and 3
     = 5 tests. The normaliser at hop 2 (eval250 gain 0) has no sign to replicate and is reported
     outside the family.
   - **exp-046:** each primary comparison ADR 0052 declares becomes one fix entry, compared with the
     arm it is applied to on eval250, and its (fix, hop) cells join this family by the same rule (an
     eval250 gain, read from exp-046's committed metrics, that is not 0). The lead sets that entry to
     `ready` (with its arms and metrics paths) or `not_merged` before `ce_exp046` runs on the fresh set.
     While it is `pending` the family is incomplete: the report gives uncorrected p only, no Holm value,
     and is labelled PARTIAL. If it is `not_merged` the family is the 5 tests above, and the report
     states the size used.
   - **Verdict per cell:** *replicated* = same sign as on eval250 and Holm p < 0.05; *same sign, not
     significant*; *opposite sign or zero*. Power is stated with the result: a gain of +1 or +7 items on
     eval250 cannot be expected to reach significance on 250 fresh items (an exact McNemar test needs at
     least 6 one-sided discordant pairs for p < 0.05 before correction), so for the normaliser the
     sign is the informative part.
7. **Metrics (secondary, descriptive, no tests):** per arm x hop (1, 2, 3, all): strict EM, any-hit,
   RHits@1 (ADR 0045 item 5), compiled and executed, each with a seeded percentile bootstrap 95% CI
   (10,000 resamples, seed 42; `exp043_report.cell`); per fix x hop the paired-bootstrap 95% CI of the
   EM gain; each fix's gain pooled over the 750 items; and each stage's fresh-set level beside its
   eval250 level (different questions, so no test). `scripts/exp047_report.py` ->
   `experiments/exp-047/metrics.json` + `.tables.md`.
8. **Not in scope:** the exp-045 prompt variant (arms C/D) is not re-decoded on the fresh set (one decode
   was approved, and the brief names exp-039's prompt). exp-043's dev/held-out split does not exist on
   the fresh set: every fresh item is held out from every fix.

## Disclosure

Before this ADR was committed, the oracle (gold-like decompositions, item 5) was run once on the fresh
set from the uncommitted working tree, to check that the fresh-set configs resolve end to end. It
involves no decode and none of the fixes. Its numbers are not reported here; `run.sh oracle` reruns it
from the committed code. The same scratch run also exercised `scripts/exp047_report.py` once as a plumbing check, feeding the oracle's compile-execute output in as the raw, repaired and repaired_norm arms (outputs in the gitignored `runs/exp-047-scratch/report/`, written 04:01 +03:00, before the code commit f25c693 at 04:07); those numbers are the fresh-set oracle ceiling, not any arm, and no family rule depends on them (review finding on PR #86).


## Amendment (pre-decode-results), 2026-12-11

Written after exp-046 merged to main (7f9841a, PR #87) and while the fresh-set decode runs on Colab from
f25c693; **no fresh-set decode result exists in this repo or was read** when it was written. It fills
item 6's exp-046 entry and changes nothing else: the primary question, the metrics, the family rule and
alpha stay as above. The decode is untouched (it runs from f25c693; no file it reads is changed here).

- **The exp-046 entry is `ready`, as three fix entries.** Item 6 says each primary comparison ADR 0052
  declares becomes one fix entry, compared with the arm it is applied to on eval250. ADR 0052 item 8's
  comparisons are {A, C, D} + {T, R, TR} vs their input. Only input **A** (exp-043 qwen_prompted after
  repair, strict) has a fresh-set analogue: the arm `repaired`. **C and D are exp-045 prompt-variant
  decodes (C, and C + the normaliser), and the prompt variant is not re-decoded on the fresh set
  (item 8)**, so C/D + T/R/TR have no fresh-set arm and are not in exp-047. The entries in
  `configs/exp047_report.json` are `exp046_T`, `exp046_R`, `exp046_TR`: arm a = `exp046_t` / `exp046_r`
  / `exp046_tr`, arm b = `repaired`, eval250 reference = `experiments/exp-046/metrics.json`
  `per_arm.A+T|A+R|A+TR.all` vs `per_arm.A.all` (read by the report, never typed). Item 5's single
  `exp046` arm is these three arms.
- **The arms.** `run.sh ce_exp046` runs the unchanged strict compile-execute on the fresh set
  (`--config metaqa_compile_execute_fresh250.json`) with only the kg-eval config swapped,
  `--kg-eval-config metaqa_kg_eval_{t,r,tr}.json` (ADR 0052 items 3 and 10), on
  `runs/exp-047/repaired/predictions/results.json`, into `runs/exp-047/exp046_{t,r,tr}/ce`. It refuses
  unless T, R, their kg-eval configs and the code that applies them equal exp-046's merge commit
  7f9841a (`EXP046_FROZEN` / `EXP046_FILES` in run.sh); the loader also checks the head sha256
  `b0c301d2...`. Not used: the `metaqa_kg_eval_entnorm_{t,r,tr}.json` variants, because their eval250
  inputs (D) do not exist on the fresh set.
- **The family, by the unchanged rule.** With exp-046's committed eval250 gains (A+T +8 / 0 / 0,
  A+R +14 / +2 / +1, A+TR +14 / +2 / +1 of 250), 7 exp-046 cells join, so the family is **12 tests**:
  repair x 3 hops, normaliser hops 1 and 3, exp-046 T hop 1, R x 3, TR x 3; Holm at 0.05. Reported
  outside it (eval250 gain 0): normaliser hop 2, T hops 2 and 3. A+R and A+TR have the same eval250
  per-hop counts; both stay in the family as ADR 0052 declares them, which only makes Holm more
  conservative. ADR 0052's limit carries over: every eval 1-hop question is a T pattern, and the fresh
  sample shares the same 161 MetaQA wordings, so the 1-hop cells test whether the gain recurs on new
  questions of the same wordings, not generalisation to new phrasing.
- **Venue and environment.** R needs torch, which the laptop venv lacks; all of `run.sh cpu_after_gpu`
  (now `ce_raw repair ce_repaired ce_repaired_norm ce_exp046 oracle report`) runs on contabo in one
  venue: a worktree `~/thesis-exp046/exp047` beside `~/thesis-exp046/thesis-qav2-data`, `PY` =
  `~/thesis-exp046/.venv/bin/python` (ADR 0052 item 9), in tmux. These CPU steps run at this branch's
  head, after merging main: exp-046 refactored the compiler, with flag off byte-identical on four
  stored eval250 runs (ADR 0052 item 3), so the raw / repaired / repaired_norm arms are computed by
  the same compiler behaviour as on eval250.
- **Disclosure (contabo plumbing check, 2026-12-11, at 7a1ec55).** `run.sh eval_set` was run on contabo
  (the drawn set equals the committed manifest; overlap 0). `run.sh ce_exp046` was run once and refused
  as designed (freeze check passed, then exit 2: no `repaired` arm yet). The T, R and TR compile-execute
  was run on a 4-item fixture into the gitignored `runs/exp-047-scratch/fixture/`: the first four fresh
  1-hop questions, with decompositions written for the check (two restating the question, two a wording
  no compiler parses), `--allow-unpinned-eval-set`, not an arm. Only the run status and the step-fallback
  counters were read (T: 2 template steps; R: 4 classifier steps, encoder 33,360,000 parameters asserted,
  head sha256 b0c301d2...; TR: 2 + 2); no EM or answer was read. No decode, no oracle.

## Consequences

- If a fix's gains replicate, the eval250 numbers of exp-043/045(/046) carry beyond the sample they were
  designed on. If they do not, those numbers are sample-specific and the thesis says so.
- exp-039 strict on eval250 stays the pre-registered headline; exp-047 is a check, not a new headline.
