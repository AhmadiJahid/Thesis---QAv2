# exp-045 run note

ADR 0051. Post-hoc and owner-requested; no direction asserted; exp-039 strict stays the headline and
exp-043's numbers stay exp-043's. Log row: `experiments/log.md`, exp-045.

## Commits

- Rules and statistical family frozen at e664d18e20bf4ceae43f870a284e698307fd2dd8 (the ADR 0051 commit);
  arm B run from it on a clean tree (`run.sh cpu_now`, laptop, .venv-cpu, rc 0).
- Arm C decode (Colab L4): 256a3f83c3f6b619be4da6ca5cd953bc496e42db, clean tree, as recorded in
  `runs/exp-045/C/decomposer/20261210_235841/config.json`.
- `run.sh cpu_after_gpu` (repair_c, after_cd, report): 43eb7a9528f5b82535f87f8afdc1bf3eedf2c5c2, clean tree
  (recorded in the C/before_ce and D/ce metrics). 43eb7a9 differs from 256a3f8 only in the notebook's
  COMMIT pin line.

## The Colab run (arm C decode)

- Launch 1 (2026-12-10, ~23:51 UTC): the 6-row smoke decode finished, then `smoke_c` failed at the smoke
  compile-execute. Colab's kernel exports `MPLBACKEND=module://matplotlib_inline.backend_inline` into
  the venv subprocess, and matplotlib 3.10.8 rejects that backend. The notebook's `finally` released
  the runtime (~4 min).
- Operator fix, environment only (no code or config change): `os.environ["MPLBACKEND"] = "Agg"` in the
  settings cell.
- Launch 2 on a fresh L4: `smoke_c` passed 23:58 (6/6 similarity few-shot; guarantee already_present 4 /
  swapped 2); `decode_c` 23:58:41 to 00:37:00 UTC (mean 3.018 s per query); gate ok; ~46 min. Paid L4
  time across both launches: ~50 min.
- Environment: Python 3.13.9 venv, torch 2.10.0+cu128, transformers 5.5.4, bitsandbytes 0.49.2;
  Qwen/Qwen3.5-9B revision c202236235762e1c871ad0ccb60c8ee5ba337b9a (ungated), 4-bit NF4, greedy,
  max_new_tokens 256, seed 42.
- Where each fact comes from: the launch times, the MPLBACKEND failure, the environment versions and the
  hub revision come from the notebook's Drive records and the operator session. The decode's
  `created_utc`, commit, clean tree, gate and results sha256 were checked against the local files.

## Checks run

- Decode gate (`runs/exp-045/C/decode_gate.json`): all 12 checks true (750 rows, commit, clean tree,
  model id, 4-bit, unguided, variant prompt, pool disjoint, similarity few-shot, ceiling asserted, not a
  dry run, not all empty); 0 empty rows; 0 rows at max_new_tokens. Single-step guarantee: already_present
  348, swapped 402. Step lines per gold hop: 1: {1: 232, 2: 12, 3: 3, 5: 3}; 2: {2: 228, 3: 13, 1: 8,
  4: 1}; 3: {3: 232, 4: 3, 2: 15}.
- `results.json` sha256 b82a9496b52fbb9837de06f4e2fe427387e1b57e371bb127fdb047e0e758d9ed on Drive and in
  `runs/exp-045/C/decomposer/20261210_235841/` after transfer (`sha256sum`).
- exp-043's frozen repair on C: 247 items not executed before repair, 212 texts changed
  (template 190, relation_synonym 49, implicit_ref 23, noop_step 9).
- Earlier checks (arm A/B stage): arm A's stored inputs match their pins; the few-shot pool is 89/89
  MetaQA train questions with 0 overlap with the 750 eval and the vanilla test split; flag-off strict
  re-run of A is byte-identical to exp-043's; exp-039's stored decode through repair_c + after_cd
  reproduces A byte-for-byte.

## Results: strict EM, counts of n

| arm | 1-hop | 2-hop | 3-hop | all | dev (249) | held-out (501) |
|---|---|---|---|---|---|---|
| A | 196 (0.784) | 214 (0.856) | 231 (0.924) | 641 (0.855) | 220 | 421 |
| B | 203 (0.812) | 214 (0.856) | 232 (0.928) | 649 (0.865) | 226 | 423 |
| C | 197 (0.788) | 212 (0.848) | 224 (0.896) | 633 (0.844) | 217 | 416 |
| D | 205 (0.820) | 212 (0.848) | 224 (0.896) | 641 (0.855) | 223 | 418 |

1-hop dev (83) / held-out (167): A 71 / 125, B 76 / 127, C 67 / 130, D 73 / 132. CIs, any-hit,
RHits@1, compiled and executed: `metrics.json` / `metrics.tables.md`.

Primary family (exact McNemar on EM, x-only:A-only, Holm m = 9): **nothing survives.** Smallest: B vs A
1-hop 7:0, p 0.0156, Holm 0.141; D vs A 1-hop 14:5, p 0.0636, Holm 0.509; C vs A and D vs A 3-hop 3:10,
p 0.0923, Holm 0.646. C vs A 1-hop 6:5, p 1.

Secondary (pooled, Holm m = 3): B vs A 8:0, p 0.0078, Holm 0.0234 (survives); C vs A 20:28, p 0.312,
Holm 0.625; D vs A 28:28, p 1.

## Verdict

- **The prompt rule did not improve 1-hop EM** (C 0.788 vs A 0.784) **and cost 3-hop EM** (0.924 ->
  0.896, -0.028; not significant after Holm).
- **The normaliser gives a small gain** (B - A +0.028, D - C +0.032 at 1 hop). It survives only in the
  pooled secondary test (B vs A) and comes mostly from the dev items its rules were written on: B - A
  dev +6/249, held-out +2/501; D - C dev +6/249, held-out +2/501. That is exp-043's overfitting flag.
- C - A also carries decode-environment drift (ADR 0051, Consequences), so it bounds the prompt effect
  plus drift.

## Residual 1-hop failures in C (`runs/exp-045/C/ce/analysis`)

- 23 compile failures (cannot_infer_relation 14, unsupported_template 9):
  - 12 are single-step decompositions the template compiler does not parse, e.g. "What film genre is
    Disraeli?", "What are some words that describe movie The Vampire Bat?", "Who is the creator of the
    film script for The Magician?", "What movies can be described with simon pegg?".
  - 11 are multi-step: 4 have the form "1. Did X act in any films? 2. What movies did X star in?", and 7
    expand the question into 2 to 5 steps.
- 13 execution failures: 7 empty results and 6 entity strings not in kb ("spoken in <film>" x2, "the
  game Tropico", a quoted "\"Wer\"", "the documentary He Said, She Said", "Google").
- D leaves the 23 compile failures as they are and cuts execution failures to 5 (the extra-word strings).

**Reading (a hypothesis from this listing, not tested).** The rule made 232/250 1-hop decompositions
single-step, but 1-hop compiled items barely moved (A 226, C 227 of 250). At 1 hop the binding limit is
now the compiler's template coverage and the residual "Did X ...?" multi-step pattern, not
decomposition length.

## Disclosure: a full arm-B trial run before the freeze (PR #85 review, I-4)

A full 750-item run of the entity normaliser on A's repaired predictions, `runs/exp-045/scratch/B_try`
(gitignored), was made at 01:59:29 (+03:00; `created_utc` 2026-12-10T22:59:29Z) from **uncommitted
code**: its snapshot records commit 5d7d243 with a dirty tree (10 files: the normaliser script and
config, the entnorm configs, `evaluate_decompositions.py`, `run_metaqa_compile_execute.py`, the
prompt-variant files). That is **before** the freeze commit e664d18 (02:08:54 +03:00). The final arm B
(`runs/exp-045/B/ce`, 02:09:13 +03:00) was run from e664d18 on a clean tree. **So a held-out arm-B
number existed before the rule list was frozen**: B_try's metrics hold arm B's EM over all 750 items
(501 of them held-out) and its `answer_details.json` gives the held-out split item by item.

What differed between the two runs, checked by diffing B_try against B/ce:

- Normaliser config: B_try recorded sha256 `261c7aad638d250974cc8aa6278e55336ccc1188c8e3af9c5ef5564e952fd0a0`;
  the committed `configs/metaqa_entity_normaliser.json` (blob 437a9545, stored with LF endings) hashes
  to the **same** `261c7aad...` on this checkout, and B/ce recorded `261c7aad...` too. The review's
  `ecf1cd6c8d8476d57698108a1169b504862586ce5b4a7c4c580e45956cec01ec` is the sha256 of the same file with
  CRLF line endings (reproduced by converting LF to CRLF and hashing), i.e. a checkout-line-ending
  artefact, not a content change. The config contents B_try used and the committed ones are
  byte-identical; the rule ids are identical (`tags_lowercase`, `strip_type_prefix`, `casefold_unique`).
- The uncommitted Python code B_try ran is not recoverable (only the config sha is snapshotted), so
  whether it differed from e664d18's code is unknown.
- Outputs: B_try's `success / compile_fail / exec_fail / answer_details.json` are byte-identical to
  B/ce's (`cmp`); the two `metaqa_e2e_metrics.json` / config snapshots differ only in `created_utc`,
  run paths and the git block. No outcome changed between the trial and the reported arm B.
