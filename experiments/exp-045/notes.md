# exp-045 run note (PARTIAL: arms A and B; C and D pending the Colab decode)

ADR 0051. Rules and family frozen at e664d18e20bf4ceae43f870a284e698307fd2dd8 (the commit that adds
the ADR); arm B and the partial report were run from that commit on a clean tree
(`bash experiments/exp-045/run.sh cpu_now`, laptop, .venv-cpu, 2026-12-11, rc 0;
log in the gitignored `runs/exp-045/cpu_now.log`).

## Checks run

- `run.sh check_inputs`: arm A's stored files (exp-043 repaired predictions sha256 7b1eb053..., the
  four strict-run dumps), kb.txt (9b4d3b30...) and the eval250 files match their pins.
- `run.sh exemplars`: the few-shot pool is 89/89 MetaQA train questions; 0 overlap with the 750 eval
  questions and the 39,093 vanilla test questions (`exemplar_provenance.json`, reproduced byte-for-byte
  from the clean commit).
- Flag-off identity: the unchanged strict compile-execute re-run on A's predictions wrote
  `success / compile_fail / exec_fail / answer_details.json` byte-identical to exp-043's stored run.
- Pipeline check for C/D: exp-039's stored qwen_prompted decode pushed through `repair_c` + `after_cd`
  reproduces A's `answer_details.json` byte-for-byte (so C - A isolates the new decode).

## Arm B (A + frozen entity normaliser) — strict EM, counts of n

| split | 1-hop | 2-hop | 3-hop | all |
|---|---|---|---|---|
| all, A | 196/250 (0.784) | 214/250 (0.856) | 231/250 (0.924) | 641/750 (0.855) |
| all, B | 203/250 (0.812) | 214/250 (0.856) | 232/250 (0.928) | 649/750 (0.865) |
| dev, A -> B | 71 -> 76 /83 | 74 -> 74 /83 | 75 -> 76 /83 | 220 -> 226 /249 |
| held-out, A -> B | 125 -> 127 /167 | 140 -> 140 /167 | 156 -> 156 /167 | 421 -> 423 /501 |

CIs, any-hit and RHits@1: `metrics.json` / `metrics.tables.md`. Items gained 8, lost 0. Rules that
resolved a lookup: tags_lowercase 7 items (1-hop), strip_type_prefix 1 (3-hop), casefold_unique 0.
B vs A exact McNemar (uncorrected; Holm over the pre-declared 9 is computed once C/D exist): 1-hop
7:0, p = 0.0156; 2-hop 0:0, p = 1; 3-hop 1:0, p = 1; pooled 8:0, p = 0.0078.

**Reading.** The gain sits mostly on the dev items the rules were written from (dev all-hops +6/249,
+0.024; held-out +2/501, +0.004). By exp-043's pre-declared flag (held-out gain < half the dev gain)
this is the overfitting pattern: expected, since the held-out-only failure kinds (quotes, "the video
game", "the documentary", "described with") were deliberately left out of the frozen list. The two
held-out gains are capitalised tag values (tags_lowercase).
