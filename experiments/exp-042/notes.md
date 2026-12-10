# exp-042: every stored MuSiQue decomposition evaluation re-scored with Han & Gardent's Break path (CPU)

ADR 0048, which extends ADR 0041 / exp-035 to every arm. This is a re-analysis: no inference and
no GPU. It is measurement only and asserts no direction. Jahid asked for it on 2026-12-09: "I need
all our experiment numbers to be on the same set of values — the Break eval."

**The table is `unified_hg_fork.md` (and `.csv`).** It gives hg_fork EM / SARI / GED overall and
per gold hop for every arm in the thesis: the 56 arms scored here, 3 aliases, and exp-030's 5
arms by reference to exp-035. `summarize.py` writes it from the two metrics files only.

## Provenance

- **Code:** `c6a4732` on `feature/42-break-rescore-all`, clean tree (`git.dirty = false` in
  `config.json`). The scorer is `scripts/break_hg_rescore.py`; its scoring code is unchanged from
  exp-035's `33ca4b8`. The one change is in `stored_aggregate`: it now accepts per-item files
  without under/over-decomposition columns (exp-010's) and reports those two values as None.
  A unit test covers it, and all 23 tests in `tests/test_break_hg_rescore.py` passed on contabo
  before the run. Config: `configs/break_hg_rescore_exp042.json` (copied in `config.json`).
  Seed 42; nothing in the scorer is random.
- **Host:** `contabo`, exp-035's venv `~/thesis/.venv`. The environment in `metrics.json` is
  identical to exp-035's: Python 3.12.3, spaCy 3.8.7, en_core_web_sm 3.8.0, networkx 3.6.1,
  numpy 2.4.1. It ran from a server worktree at `c6a4732` in tmux session `thesisRescore`, with
  `--workers 6`.
- **Run:** start 2026-12-09T00:49:33+01:00, end 02:45:05, exit 0, wall clock 6927.5 s.
  A `--limit 3` smoke run came first (`runs/exp-042/smoke_limit3`); no number from it is used.
- **Wall clock is two jobs.** exp-027 and exp-037 qwen_unguided_rerun took about 6,900 s per
  variant (`wall_seconds_per_job`). Every other job took at most 193 s. This matches exp-035,
  where qwen3_5_9b took 8,258 s. Both arms are Qwen3.5-9B unguided prompting, and both have
  a 141-step prediction.
- **Inputs:** the 56 per-item files went to the server by tar over ssh, and `md5sum -c` passed
  on all 56. Their sha256 is in `metrics.json` → `inputs`. exp-037's four files existed only
  on Google Drive (`MyDrive/thesis-exp-037/runs/exp-037/<arm>/eval/eval_per_item.json`). They
  were fetched with the Drive connector into the laptop's `runs/exp-037/<arm>/eval/`. Each has
  600 rows, and its `predictions_path` names its own arm.
- **Outputs:** `runs/exp-042/full/` (gitignored; `per_item.json` 11.6 MB). `metrics.json` md5 is
  `f5b85d052a0132821111d092d6db498a` on both hosts. `run_notes_autogen.md` is the note the
  script wrote. Its "Items per arm: 600" line comes from the first arm only: the 18 exp-010
  arms have 750 rows.

## Input check (`check_stored.py`, output `stored_check.json`)

For every arm, the stored repo-port overall EM / SARI / GED, recomputed from its per-item file,
was compared at a tolerance of 1e-12:

- **against the `eval_metrics.json` beside the file:** equal on 52/52 arms that have one. The
  4 exp-037 files came from Drive without one.
- **against committed experiment metrics** (on `origin/main`, plus `origin/exp-036-037-results`
  for exp-036/037 while PR #75 is open): a match on all 38 pinned-600 arms. The 18 exp-010 arms
  have no committed Break triple, because exp-010's `metrics.json` predates the Break columns.
  For those arms the beside-file check is the only check.
- `metrics.json` → `stored_repo_port` equals `stored_check.json` on 56/56 arms.

## Inventory

120 `eval_per_item.json` files under the laptop's `runs/`. A file's scorer inputs are its sorted
(item_id, pred_steps, gold_steps, question, gold_hop_count) tuples. Fingerprinting those inputs
reduces the 120 files to the following.

| group | arms scored | eval set | file used |
|---|---|---|---|
| exp-004 / 005 (oracle_guided, unguided, unguided_capped), exp-009 (mixed, oracle_hop_matched), exp-012 router_guided | 9 | pinned 600 | `exp-016/<arm>/` (latest re-score; same inputs as exp-011 and the originals) |
| exp-013 | 1 | pinned 600 | `exp-013/eval/` |
| exp-008 full_train, exp-015, exp-020..028 | 11 | pinned 600 | `exp-032/exp-0NN/eval/` (ADR 0039 re-parse) |
| exp-033 seed1..3 | 3 | pinned 600 | `exp-033/seedN/eval/` |
| exp-034 size3000..10000 | 8 | pinned 600 | `exp-034/sizeN/eval/` (re-parsed exp-031) |
| exp-036 eval_4bit, eval_fp16 | 2 | pinned 600 | `exp-036/eval_*/` |
| exp-037 mistral/qwen x count_first/unguided_rerun | 4 | pinned 600 | Drive copies, `exp-037/<arm>/eval/` |
| exp-010 3 strategies x 2 retrievers x 3 masking modes | 18 | pool_sweep dev 750 | `pool_sweep/eval/<cell>/` |

**Aliases (same inputs; the table repeats the source row and says so):** exp-012
oracle_guided_rescored = exp-004 oracle_guided; exp-012 unguided_rescored = exp-004 unguided;
exp-034 size2000 = exp-032 exp-020. exp-030's five arms are exp-035's (full dev, by reference).

**Skipped:**
- *Superseded by the re-parse:* the stored exp-015 / exp-020 / exp-023 originals, the 9 exp-031
  originals, and `eval_stored_same_code` (exp-032's identity check).
- *Duplicates:* `exp-034/attempt1_dirty/*`, whose inputs are identical to the final exp-034
  files. Also the `exp-008`, `exp-011`, `exp-012` and `exp-026/arm_comparison` copies.
- *Checks and smokes:* `exp-030/pinned_identity_check` (= exp-021's inputs),
  `exp-030/smoke_gen5_eval`, `runs/smoke/*`.
- *Out of scope:* the exp-008 original `arm_comparison/full_train`, which predates the Break
  columns; its inputs are scored as exp-008.
- *No per-item MuSiQue decomposition file:* exp-040 / exp-041 (not finished), exp-038 (no
  per-item file on the laptop), exp-017 (end-to-end QA), exp-039 (MetaQA).

## Method

Identical to exp-035 (its notes, "Method"): `hg_fork` is primary and `hg_paper_literal` is a
sensitivity check. The repo-port values are each arm's stored values. **No paired test
family:** `paired_family.pairs = []`, fixed in the log row before any number. Every
experiment's own tests stay as recorded; this table is descriptive.

## Results

See `unified_hg_fork.md`. Every value in it is printed by
`summarize.py runs/exp-042/full/metrics.json configs/break_hg_rescore_exp042.json experiments/exp-035/metrics.json`.

- **GED drops:** 2 items in total, one per variant in each of exp-027 and exp-037
  qwen_unguided_rerun, both at hop 4 (over 180 s). Every other arm dropped none.
- **Direction of the scorer change:** on every one of the 56 arms, hg_fork EM and SARI are
  higher than the repo port and hg_fork GED is lower. exp-035 saw the same on its 5 arms. This
  is a property of the scorer path, not of any arm.
- **Eval sets differ:** pinned-600 rows, pool_sweep-750 rows and full-dev rows are not
  comparable with each other (CLAUDE.md, evidence discipline).

## Caveats carried

- Every exp-035 caveat applies unchanged: the gold is MuSiQue's, not Han & Gardent's rewritten
  gold; spaCy 3.8.7 is used, not 2.1.9; the GED budget is checked only between approximations;
  the parity check against the fork was not run.
- **Issue #57:** the repo evaluator joins gold by question text. On the pinned 600, one row
  (`3hop2__127483_125104_10557`) is scored against its twin's gold. On the pool_sweep sample
  the number of affected rows was not checked.
- **v1 arms (exp-004/005/009/012/013) and exp-010 are scored as stored.** Their predictions
  predate the PR #61 scaffold parser and were never re-parsed. Only exp-008, 015 and 020..028
  (exp-032) and exp-031 (exp-034) were re-parsed.
- **exp-037's per-item files come from Drive, not from a laptop run directory.** Their stored
  values match PR #75's committed `experiments/exp-037/metrics.json` exactly. That file is not
  on main until PR #75 merges.
