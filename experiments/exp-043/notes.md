# exp-043 — post-hoc mechanical compile repair of exp-039 (ADR 0049)

**Label: post-hoc, owner-requested repair analysis. The strict exp-039 result stays the
pre-registered headline.** CPU only, no decoding. Rules frozen at `0025a42` before any repaired
EM was computed; everything below was run from that commit with `bash experiments/exp-043/run.sh all`
(log: `runs/exp-043/run_all.log`, not committed). Every number here is read from
`experiments/exp-043/metrics.json` / `metrics.tables.md`, written by `scripts/exp043_report.py`.

## Inputs and reproduction check

- The four decomposer `results.json` files of the exp-039 Colab run (launch commit `e6fd804`),
  fetched from Drive (`MyDrive/thesis-exp-039/runs/exp-039/<arm>/decomposer/<ts>/`), sha256 pinned
  in `run.sh`. Arm identity checked from each sibling `config.json` (model, adapter, `--no-few-shot`).
- The eval set was re-drawn locally with `scripts/build_metaqa_eval_set.py` from the pinned mirror
  files (sha256 match `configs/metaqa_eval_set.json`): the manifest equals
  `experiments/exp-039/eval_set_manifest.json`.
- BEFORE (the unchanged strict compile-execute on the stored text) reproduces the Colab exp-039
  counts exactly: EM 482 (122/157/203) qwen_prompted, 433 (105/156/172) mistral_prompted,
  4 (4/0/0) mistral_ft, 4 (4/0/0) qwen_ft; oracle 734 (234/250/250).

## What was repaired (all 750 items; only items with no answer set were touched)

| arm | no answer before | text changed | newly compiled | newly executed | newly EM | lost EM |
|---|---|---|---|---|---|---|
| qwen_prompted | 254 | 230 | 172 | 167 | 159 | 0 |
| mistral_prompted | 306 | 255 | 162 | 141 | 136 | 0 |
| mistral_ft | 746 | 739 | 402 | 299 | 250 | 0 |
| qwen_ft | 746 | 746 | 562 | 433 | 313 | 0 |

Items in which each class fired (an item can carry several classes; "newly EM" counts an item
under every class that fired in it):

| arm | musique_arrow | template | relation_synonym | format | noop_step | implicit_ref |
|---|---|---|---|---|---|---|
| qwen_prompted | - | 206 (EM +144) | 51 (+38) | 1 (+0) | 28 (+21) | 23 (+14) |
| mistral_prompted | - | 206 (+107) | 73 (+46) | 13 (+2) | 38 (+32) | 1 (+0) |
| mistral_ft | 654 (+242) | 204 (+62) | 67 (+20) | 641 (+171) | 3 (+1) | - |
| qwen_ft | 706 (+310) | 128 (+66) | 58 (+33) | 673 (+247) | 29 (+20) | - |

Per-hop counts are in `metrics.json` `repairs.<arm>.per_hop`.

## BEFORE vs AFTER (strict; every item scored, a failure counts 0; bootstrap 95% CI)

See `metrics.tables.md` for the full table (EM, any-hit, RHits@1 per arm and hop, plus the
oracle). EM, all three hops:

| arm | EM before | EM after |
|---|---|---|
| qwen_prompted | 0.643 [0.608, 0.676] | 0.855 [0.829, 0.879] |
| mistral_prompted | 0.577 [0.541, 0.612] | 0.759 [0.728, 0.788] |
| mistral_ft | 0.005 [0.001, 0.011] | 0.339 [0.305, 0.373] |
| qwen_ft | 0.005 [0.001, 0.011] | 0.423 [0.388, 0.459] |
| oracle (ceiling) | 0.979 [0.968, 0.988] | (not repaired) |

## Dev vs held-out (the check on rules written after seeing dev failures)

EM gain (after minus before, all hops): qwen_prompted dev 0.237 / held-out 0.200; mistral_prompted
0.213 / 0.166; mistral_ft 0.305 / 0.347; qwen_ft 0.398 / 0.427. The pre-declared overfitting flag
(held-out gain below half the dev gain) fires for **no** arm. The prompted arms gain somewhat less
on held-out than on dev (as expected for rules read off dev), the adapters slightly more.

## Sensitivity: the reversed `[#k] >> P` reading

Only the adapter arms use it: 148 mistral_ft items and 240 qwen_ft items contain a placeholder arrow
step that took the reverse wording. Scoring all of them as failures: mistral_ft EM 0.296
[0.264, 0.329] (hop 1/2/3: 0.336 / 0.540 / 0.012), qwen_ft 0.361 [0.327, 0.396] (0.360 / 0.720 /
0.004). The prompted arms are unaffected.

## exp-039's family on the repaired numbers (secondary, labelled; exact McNemar on EM, Holm m = 6)

| a vs b | hop | EM a | EM b | a-only:b-only | Holm p |
|---|---|---|---|---|---|
| mistral_ft vs mistral_prompted | 1 | 0.336 | 0.764 | 8:115 | 6.24e-25 |
| mistral_ft vs mistral_prompted | 2 | 0.592 | 0.704 | 49:77 | 0.0316 |
| mistral_ft vs mistral_prompted | 3 | 0.088 | 0.808 | 7:187 | 7.61e-46 |
| qwen_ft vs qwen_prompted | 1 | 0.360 | 0.784 | 5:111 | 1.62e-26 |
| qwen_ft vs qwen_prompted | 2 | 0.860 | 0.856 | 29:28 | 1 |
| qwen_ft vs qwen_prompted | 3 | 0.048 | 0.924 | 0:219 | 1.42e-65 |

Prompting stays ahead in 5 of 6 cells after the repair (all Holm-significant); at 2 hops Qwen's
adapter ties prompting (29:28). BEFORE, all six cells favoured prompting at Holm p < 1e-28 because
the adapters compiled almost nothing (`metrics.tables.md`).

**Why the adapters still lose at 1 and 3 hops: decomposition shape, not parsing.** On the 3-hop
questions mistral_ft wrote 2 steps for 174/250 and qwen_ft for 232/250 (stored text); the AFTER
3-hop failures are mostly `type_mismatch` and `empty_result` (mistral_ft 139 / 54, qwen_ft 58 / 105
of the failures). At 1 hop they typically add a hop (e.g. "X >> present in work / #1 >> cast member").
These are the under- and over-decomposition the MuSiQue adapters are known for and were left
unrepaired by design (ADR 0049 item 5).

## Comparison with published MetaQA results (vanilla test, 1 / 2 / 3-hop)

Published rows are copied from `experiments/exp-039/literature.md` (read in the papers on
2026-11-27; see that file for ids and caveats). Ours are a 250-per-hop sample with 95% CIs, the
others full test sets unless stated. EM is never in a Hits@1 column; RHits@1 (expected Hits@1 of a
random pick from our unranked set) and any-hit sit beside Hits@1 and hit-rate rows. The comparison
is directional, not a ranking.

| Method | Metric | 1 / 2 / 3-hop | Setting | Backbone |
|---|---|---|---|---|
| VRN | Hits@1 | 97.5 / 89.9 / 62.5 | supervised (MetaQA train) | – |
| KV-MemNN (in VRN) | Hits@1 | 95.8 / 25.1 / 10.1 | supervised | – |
| KV-Mem (in PullNet) | Hits@1 | 96.2 / 82.7 / 48.9 | supervised | – |
| GraftNet (in PullNet) | Hits@1 | 97.0 / 94.8 / 77.7 | supervised | – |
| PullNet | Hits@1 | 97.0 / 99.9 / 91.4 | supervised | – |
| EmbedKGQA | Hits@1 | 97.5 / 98.8 / 94.8 | supervised | RoBERTa |
| NSM | Hits@1 | 97.1 / 99.9 / 98.9 | supervised | – |
| TransferNet | Hits@1 | 97.5 / 100 / 100 | supervised | – |
| RoG | Hits@1 | – / – / 84.81 | fine-tuned on 1,000 MetaQA samples | LLaMA2-Chat-7B |
| KG-Agent | not stated (Hits@1 likely) | 97.1 / 98.0 / 92.1 | instruction-tuned | LLaMA2-7B |
| LLM-Planned BFS, LoRA | hit rate | 0.999 / 0.994 / 0.863 | fine-tuned on 10k MetaQA questions/hop | Qwen3-4B |
| KB-BINDER | Hits@1 | 93.5 / 99.6 / 96.4 | training-free, 5-shot | Codex |
| StructGPT | Hits@1 | 94.2 / 93.9 / 80.2 (0-shot); 97.1 / 97.3 / 87.0 (32-shot) | training-free | gpt-3.5-turbo |
| KG-GPT | Hits@1 | 96.3 / 94.4 / 94.0 | training-free, 12-shot | ChatGPT |
| Interactive-KBQA | probably F1 | 96.75 / 98.47 / 93.55 | few-shot, 300-question sample | GPT-4 |
| LLM-Planned BFS | hit rate | 0.874 / 0.752 / 0.230 | training-free, zero-shot | Qwen3-4B |
| LatWeave | exact set match | 0.9447 / 0.6239 / 0.5304 | training-free, 9-shot planner | not named |
| **exp-043 qwen_prompted, after repair** | EM (exact set) | 0.784 [0.732, 0.832] / 0.856 [0.812, 0.896] / 0.924 [0.892, 0.956] | training-free, few-shot MetaQA exemplars | Qwen3.5-9B |
| **exp-043 qwen_prompted, after repair** | RHits@1 | 0.819 [0.774, 0.862] / 0.856 [0.812, 0.896] / 0.924 [0.888, 0.956] | training-free, few-shot MetaQA exemplars | Qwen3.5-9B |
| **exp-043 qwen_prompted, after repair** | any-hit | 0.860 [0.816, 0.900] / 0.856 [0.812, 0.900] / 0.924 [0.892, 0.956] | training-free, few-shot MetaQA exemplars | Qwen3.5-9B |
| **exp-043 mistral_prompted, after repair** | EM (exact set) | 0.764 [0.712, 0.816] / 0.704 [0.644, 0.760] / 0.808 [0.756, 0.856] | training-free, few-shot MetaQA exemplars | Mistral-7B |
| **exp-043 mistral_prompted, after repair** | RHits@1 | 0.791 [0.743, 0.839] / 0.704 [0.648, 0.760] / 0.809 [0.758, 0.857] | training-free, few-shot MetaQA exemplars | Mistral-7B |
| **exp-043 mistral_prompted, after repair** | any-hit | 0.820 [0.772, 0.868] / 0.704 [0.648, 0.760] / 0.812 [0.764, 0.860] | training-free, few-shot MetaQA exemplars | Mistral-7B |
| **exp-043 qwen_ft, after repair** | EM (exact set) | 0.360 [0.300, 0.420] / 0.860 [0.816, 0.900] / 0.048 [0.024, 0.076] | MuSiQue-trained LoRA, no MetaQA training, zero-shot on MetaQA | Qwen3.5-9B |
| **exp-043 qwen_ft, after repair** | RHits@1 | 0.378 [0.320, 0.439] / 0.860 [0.816, 0.904] / 0.052 [0.028, 0.080] | same | Qwen3.5-9B |
| **exp-043 qwen_ft, after repair** | any-hit | 0.400 [0.340, 0.460] / 0.860 [0.816, 0.900] / 0.052 [0.028, 0.080] | same | Qwen3.5-9B |
| **exp-043 mistral_ft, after repair** | EM (exact set) | 0.336 [0.276, 0.396] / 0.592 [0.532, 0.652] / 0.088 [0.056, 0.124] | MuSiQue-trained LoRA, no MetaQA training, zero-shot on MetaQA | Mistral-7B |
| **exp-043 mistral_ft, after repair** | RHits@1 | 0.349 [0.291, 0.408] / 0.592 [0.528, 0.652] / 0.088 [0.056, 0.124] | same | Mistral-7B |
| **exp-043 mistral_ft, after repair** | any-hit | 0.364 [0.304, 0.424] / 0.592 [0.532, 0.652] / 0.092 [0.060, 0.128] | same | Mistral-7B |
| exp-039 oracle (gold-like decompositions; the ceiling of this KB) | EM / RHits@1 / any-hit at 1-hop | EM 0.936 [0.904, 0.964], RHits@1 0.969 [0.953, 0.983], any-hit 1.000; 1.000 at 2 and 3 hops on all three | – | – |

Where the repaired arms stand (same-metric pairs only; "inside" = the published value lies in our CI):

- **vs the open-model training-free row (LLM-Planned BFS zero-shot, Qwen3-4B, hit rate) on any-hit:**
  qwen_prompted is inside at 1 hop (0.860 vs 0.874), above at 2 hops (0.856 [0.812, 0.900] vs
  0.752) and far above at 3 hops (0.924 vs 0.230). mistral_prompted is below at 1 hop (0.820
  [0.772, 0.868] vs 0.874), inside at 2 hops (0.704 [0.648, 0.760] vs 0.752), above at 3 hops.
- **vs LatWeave (training-free, exact set match) on EM:** both prompted arms are below at 1 hop
  (0.784 and 0.764 vs 0.9447, which is above this KB's own 1-hop EM ceiling of 0.936 from the oracle,
  so the two are not on the same footing) and above at 2 hops (0.856, 0.704 vs 0.6239) and 3 hops
  (0.924, 0.808 vs 0.5304).
- **vs the GPT-class training-free Hits@1 rows (KB-BINDER, StructGPT, KG-GPT) on RHits@1:** below at
  1 and 2 hops for both arms. At 3 hops qwen_prompted's 0.924 [0.888, 0.956] is above StructGPT
  (80.2 zero-shot, 87.0 32-shot), has KG-GPT's 94.0 inside its CI, and is below KB-BINDER's 96.4.
- **vs supervised and MetaQA-fine-tuned rows (qwen_prompted RHits@1 / any-hit):** below every row
  at 1 hop. At 2 hops below every row except the two KV-Mem baselines (25.1, 82.7), which it is
  above. At 3 hops above VRN, both KV-Mem baselines, GraftNet, RoG (84.81) and LLM-Planned BFS LoRA
  (0.863); PullNet (91.4), EmbedKGQA (94.8) and KG-Agent (92.1, metric not stated) lie inside its
  CI; below NSM (98.9) and TransferNet (100).
- **The MuSiQue adapters (zero-shot on MetaQA)** are below every training-free row at 1 and 3 hops.
  At 2 hops qwen_ft's any-hit 0.860 [0.816, 0.900] is above LLM-Planned BFS zero-shot (0.752) and
  its EM 0.860 is above LatWeave's 0.6239; mistral_ft's 2-hop any-hit 0.592 is below 0.752.

## Verdict

The mechanical repair moves every arm a lot: Qwen prompting from EM 0.643 to 0.855 over 750
questions, Mistral prompting from 0.577 to 0.759, and the two MuSiQue adapters from 0.005 to 0.339
(Mistral) and 0.423 (Qwen), with no item losing EM and held-out gains close to dev gains. After
repair, Qwen3.5-9B prompting with a symbolic executor is competitive with the published
training-free systems only where the comparison is fair to it: it matches or beats the one
open-model training-free row (Qwen3-4B planned BFS) on any-hit at every depth, beats LatWeave's
exact-set match at 2 and 3 hops, and at 3 hops its RHits@1 sits with the GPT-class Hits@1 numbers
(above StructGPT, level with KG-GPT, below KB-BINDER) and with the middle of the supervised rows.
It does not reach the GPT-class or the strong supervised systems at 1 and 2 hops, which report
89.9 to 100 Hits@1 there while our arm is at 0.819 and 0.856 RHits@1. The adapters' remaining gap is the shape of their decompositions (extra hop at 1 hop,
two steps for three hops), which is reasoning, not parsing, and stays unrepaired; the exp-039 finding
that prompting beats the MuSiQue adapter on MetaQA survives the repair in 5 of 6 cells, with a tie
for Qwen at 2 hops. All of this is post-hoc and directional: our numbers are a 250-per-hop sample
under a parser written after seeing a third of the failures.
