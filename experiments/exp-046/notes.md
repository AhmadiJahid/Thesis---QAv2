# exp-046 run note

ADR 0052. Post-hoc and owner-requested; exp-039 strict stays the headline; exp-043's and exp-045's
numbers stay theirs. Log row: `experiments/log.md`, exp-046.

## Commits and order

1. ADR 0052 and exp-046 reserved on main (d6cb59f).
2. Labels and T built on the laptop from MetaQA train only; R built on contabo (torch). No eval
   decode, decomposition, failure text or answer was read while building; the eval question files
   were read only to drop 2 train lines with identical text.
3. **Freeze: 5af6d7d** (T config, R head sha256 b0c301d2..., R config, ADR 0052 with arms and
   family, pre-run log row) - pushed before any run on the 750.
4. Run: contabo, `PY=../.venv/bin/python bash experiments/exp-046/run.sh all` at 26b90cb (clean tree;
   differs from 5af6d7d only in run.sh's identity gate, below). One earlier attempt at 5af6d7d stopped
   at the identity gate before any arm ran (below).

## Checks run

- **Flag-off identity, laptop:** the strict compile-execute with the base kg-eval configs on the four
  stored inputs (exp-039 qwen_prompted raw decode, exp-043 A, exp-045 C, exp-045 D with the
  normaliser) wrote all four analysis dumps byte-identical (sha256) to the stored ones: 16/16.
- **Flag-off identity, contabo:** the first `run.sh all` at 5af6d7d exited 3 at the identity gate: the
  stored dumps were written on Windows (CRLF), contabo writes LF; `json.tool`-normalised diffs were
  empty. The gate now compares CRLF->LF-normalised hashes and logs which kind of identity holds; the 16
  identity dumps were produced at 5af6d7d (the compiler is unchanged at 26b90cb, whose `ce` step reused them)
  and are identical to the stored ones up to line endings. No arm had run before that.
- **Cross-platform arm check:** the three T arms re-run on the laptop give dumps identical (LF-normalised)
  to contabo's.
- **Encoder size:** intfloat/e5-small-v2 33,360,000 parameters, asserted under the 8e9 ceiling at
  every R load.
- **Lost EM:** 0 for every arm (a fix only touches steps that failed to compile).
- Tests: `tests/test_exp046_step_fallback.py` 17 passed; full suite on branch vs main: the same 5
  pre-existing failures on both (see PR).

## Held-out train measurements (`train_build_summary.json`)

| | n | result |
|---|---|---|
| T coverage | 9,611 held-out lines | 9,611 matched (1.000) |
| T correct (label in KB label set and entity = topic) | 9,067 labelled | 9,061 (0.9993) |
| R, gold topic masked | 9,067 | 9,057 (0.9989) |
| R end to end (KB mentions + admissibility + head), joint_max_prob | 9,067 | 8,936 (0.9856) |
| R end to end, longest_admissible | 9,067 | 8,785 (0.9689) |
| R grouped 5-fold by wording pattern (build split) | 81,926 | 81,841 (0.9990) |

MetaQA reuses a small set of wordings across its splits (161 patterns), so held-out train is an
optimistic proxy for model-written steps. **Shared wordings (review of PR #87):** every eval 1-hop question is itself an instance of a T pattern (250/250, with the captured entity equal to the gold topic; 40 2-hop and 57 3-hop questions also match a pattern, all with the wrong entity). A 1-hop step that restates its question is therefore covered by construction, so the 1-hop gain measures that the compiler now parses MetaQA's own question wordings, not generalisation to new phrasing. exp-047's fresh sample shares the same 161 wordings and cannot test that either.

## Results: strict EM (counts of 250 / 750)

| arm | 1-hop | 2-hop | 3-hop | all | compiled 1-hop | dev (249) / held-out (501), all hops |
|---|---|---|---|---|---|---|
| A | 0.784 (196) | 0.856 (214) | 0.924 (231) | 0.855 (641) | 226 | 220 / 421 |
| A+T | 0.816 (204) | 0.856 | 0.924 | 0.865 (649) | 235 | 220 / 429 |
| A+R = A+TR | 0.840 (210) | 0.864 (216) | 0.928 (232) | 0.877 (658) | 247 | 221 / 437 |
| C | 0.788 (197) | 0.848 (212) | 0.896 (224) | 0.844 (633) | 227 | 217 / 416 |
| C+T | 0.828 (207) | 0.848 | 0.896 | 0.857 (643) | 237 | 217 / 426 |
| C+R = C+TR | 0.864 (216) | 0.860 (215) | 0.896 | 0.873 (655) | 250 | 221 / 434 |
| D | 0.820 (205) | 0.848 (212) | 0.896 (224) | 0.855 (641) | 227 | 223 / 418 |
| D+T | 0.860 (215) | 0.848 | 0.896 | 0.868 (651) | 237 | 223 / 428 |
| D+R = D+TR | 0.900 (225) | 0.860 (215) | 0.896 | 0.885 (664) | 250 | 228 / 436 |
| oracle (ceiling) | 0.936 (234) | 1.000 (250) | 1.000 (250) | 0.979 (731) | 250 | 247 / 487 |

1-hop dev (83) / held-out (167): A 71/125, A+T 71/133, A+R 71/139; C 67/130, C+T 67/140, C+R 71/145;
D 73/132, D+T 73/142, D+R 78/147; oracle 81/153. CIs: `metrics.json`.

**Primary family (Holm m = 27; gains:losses):** survive Holm — A+R and A+TR 1-hop (14:0, Holm 0.0028),
C+T 1-hop (10:0, Holm 0.041), C+R and C+TR 1-hop (19:0, Holm 9.5e-05), D+T 1-hop (10:0, Holm 0.041),
D+R and D+TR 1-hop (20:0, Holm 5.2e-05). Not after Holm: A+T 1-hop (8:0, p 0.0078, Holm 0.148); every
2-hop and 3-hop cell (at most 3:0). **Secondary pooled (Holm m = 9):** all nine survive (A+T 8:0 Holm
0.0078 ... D+R 23:0 Holm 2.2e-06).

Fallback use (compiled items): T compiled 9 (A) / 11 (C, D) steps; R alone 40 (A) / 51 (C, D) steps in
35 / 41 items; with T first, R handled what T did not and the end result was identical to R alone on
all three inputs. Newly compiled items vs EM gained: A+R 35 -> 17, C+R 41 -> 22, D+R 41 -> 23 (the
rest execute to a wrong or empty answer, or fail on a later step).

## Reading (post-hoc; no direction was asserted in advance)

- At 1 hop the compiler's coverage, not the decomposer, was the binding limit the exp-045 note
  hypothesised: with R the 1-hop compile rate reaches 250/250 on C and D, and D+R 1-hop EM 0.900 is
  within 0.036 of the oracle's 0.936 (the 16 KB-ceiling items cap everything at 0.936).
- T alone recovers about half of what R recovers; T then R equals R alone on these inputs, so T adds
  nothing once R is on.
- The gains are on held-out items as much as on dev items (e.g. C+R vs C 1-hop: dev +4, held-out +15),
  so they do not come from the exp-043 dev split the earlier rules were written on; T and R never saw
  either split.
- 2/3-hop gains are small (<= 3 items) and not significant: those failures are mostly type_mismatch,
  which neither fix touches by design.
- Limits: post-hoc; T's wordings are MetaQA's own (the decomposer's few-shot exemplars are MetaQA train
  questions), so this says nothing about other datasets; the generalisation check is exp-047's fresh
  sample, to be run by the lead with these frozen configs.
