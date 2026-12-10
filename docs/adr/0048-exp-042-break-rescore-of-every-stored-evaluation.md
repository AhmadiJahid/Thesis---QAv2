# 0048 — exp-042: Break re-score of every stored evaluation (inventory, canonical files, aliases)

- **Status:** accepted. The ask is Jahid's (2026-12-09: "I need all our experiment numbers to be
  on the same set of values — the Break eval. If a run doesn't have it, do it for the runs.").
  Items 1–6 are implementer conventions written with exp-042 (lead session under Jahid's grant
  of technical authority), Jahid's to reverse.
- **Date:** 2026-12-09.
- Extends [0041](./0041-memo-audit-tier-0-han-gardent-break-rescore.md) from exp-030's five arms to
  every stored evaluation. It changes none of 0041's scoring decisions.

## Context

exp-035 (ADR 0041) re-scored only exp-030's five full-dev arms with Han & Gardent's scorer path
(`scripts/break_hg_rescore.py`). Every other MuSiQue decomposition evaluation in the log was
still reported only on the repo port (docs/METRICS.md §2.2, ADR 0026), so no single table put
all arms on one scorer. `runs/` holds 120 `eval_per_item.json` files. Many are copies of the
same predictions: re-scores (exp-011, exp-016), comparison copies (`arm_comparison/`),
identity checks, and the re-parses of exp-032/034 (ADR 0039).

## Decision

1. **Same scorer, same settings as exp-035.** Variants `hg_fork` (primary) and
   `hg_paper_literal`, spaCy `en_core_web_sm`, GED budget 180 s, exp-035's contabo venv. The only
   code change lets the repo-port side-by-side accept per-item files that have no
   under/over-decomposition columns (exp-010's pool_sweep files). No re-scored number depends on
   those columns.
2. **One arm per distinct prediction set.** Scorer inputs are fingerprinted as the sorted
   (item_id, pred_steps, gold_steps, question, gold_hop_count) tuples. Identical inputs give
   identical scores, so an identical set is scored once. Its other names are listed as
   **aliases** that repeat the source arm's row: exp-012's oracle_guided and unguided equal
   exp-004's, exp-034 size2000 equals exp-032's exp-020, and exp-030's five arms are exp-035's.
3. **Canonical file = the latest evaluation of the current parse.** exp-008 full_train,
   exp-015 and exp-020..028 use exp-032's re-parsed files. exp-031's sizes use exp-034's re-parsed
   files (ADR 0039). The v1 arms of exp-004/005/009/012 use exp-016's re-score files; they are the
   same predictions as exp-011's and the originals. Stored pre-re-parse files (exp-015, exp-020,
   exp-023 originals, exp-031, `eval_stored_same_code`) and exp-034's `attempt1_dirty` are
   superseded and not scored. `attempt1_dirty` is byte-identical in scorer inputs to the final
   exp-034 files.
4. **Included beyond the pinned 600:** exp-010's 18 pool_sweep cells on their own 750-row dev
   sample, reported as a separate eval set. Not comparable with pinned-600 rows.
5. **Excluded:** exp-040 and exp-041 (not finished when this ran), exp-017 and exp-039 (not
   decomposition evaluations), smoke and identity-check files.
6. **Descriptive only.** No paired family (`paired_family.pairs = []`). Every earlier
   experiment's own test family stays where it is. The input check is that each arm's stored
   repo-port overall EM / SARI / GED equal its `eval_metrics.json`, and equal the committed
   experiment metrics where those carry the Break columns.

## Alternatives considered

- **Score every file, duplicates included:** about 2x the CPU for numbers that are identical
  by construction.
- **Score the stored pre-re-parse files too:** they are superseded by ADR 0039's re-parse.
  Scoring them would put two values on one arm with no rule for which one the thesis uses.
- **Drop exp-010 because exp-040 re-runs masking on v2:** exp-040 has not finished, and Jahid
  asked for every run.
