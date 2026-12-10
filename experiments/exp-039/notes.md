# exp-039 — MetaQA end-to-end through the direct-KG backend: run note

ADR 0045; design in `run.sh` and the log row. Run on Colab (NVIDIA L4, 23,034 MiB, driver 580.82.07) on
2026-12-08/09 from commit `e6fd804a60ba69887e8aee5435cdbff84985fcd0` (Drive
`MyDrive/thesis-exp-039/launch_sha.txt`; every step in `colab_steps.jsonl`, every decomposer snapshot and
the report config record it, clean tree). Seed 42, 4-bit NF4, greedy, eval250 (750 rows, 250/hop).

**Committed here:** `metrics.json`, copied unchanged from Drive
`runs/exp-039/report/arm_report_metrics.json` (sha256 `00997a69…d08a`), written on Colab by
`scripts/metaqa_arm_report.py` (`run.sh report`, rc=0). `run_configs/<arm>.json` are the per-arm decomposer
snapshots (`runs/exp-039/<arm>/decomposer/<ts>/config.json`) and `run_configs/arm_report.json` is the
report's config snapshot. Heavy outputs stay on Drive under `MyDrive/thesis-exp-039/runs/exp-039/`; the
laptop's ignored `runs/exp-039/` holds the four arm `results.json`, the decomposer snapshots, the report
files, `colab_steps.jsonl`, the eval-set manifest, the arm logs, `driver.log` and the executed notebook.
The per-item compile-execute outputs (`ce/`, `ce_lenient/`) were not copied; the report was not re-run.

## Completion (Drive `runs/exp-039/colab_steps.jsonl`)

| step | rc | wall s | sampled peak MiB (whole GPU) | run dir |
|---|---|---|---|---|
| eval_set | 0 | 4 | 3 | — |
| smoke | 0 | 163 | 8,070 | `smoke/decomposer/20261208_235923` |
| oracle | 0 | 21 | 3 | `oracle/ce` |
| qwen_prompted | 0 | 2,639 | 12,818 | `decomposer/20261209_000228` |
| mistral_prompted | 0 | 2,249 | 9,496 | `decomposer/20261209_004627` |
| mistral_ft | 0 | 1,897 | 19,142 | `decomposer/20261209_012356` |
| qwen_ft | 0 | 2,656 | 13,760 | `decomposer/20261209_015534` |
| report | 0 | 6 | 5,705 | `report/` |

One launch, attempt 1, no retries (`driver.log`). The peak-VRAM column samples the whole GPU; another
job's setup (exp-041) started on the same runtime at 01:51 UTC (Drive `thesis-colab-runs/session.md`),
during mistral_ft, so that arm's peak is not its own footprint.

`qwen_ft` was conditional on the exp-036 adapter existing; it existed, and the arm ran (no
`SKIPPED_no_adapter.txt`).

**Eval set.** The drawn manifest equals the committed `experiments/exp-039/eval_set_manifest.json`
(checked locally, `created_utc` dropped: identical). Every arm loaded 750 rows (250/250/250).

**Health** (from each `results.json`, n = 750): 750 distinct query ids, 0 empty decompositions in every
arm; rows that hit `max_new_tokens`: qwen_prompted 0, mistral_prompted **22**, mistral_ft 0, qwen_ft 0;
0 rows stopped at the step-line cap. Prompted arms: few-shot source `similarity` on 750/750; adapter arms:
`none` on 750/750 (`no_few_shot: true`), and the adapter prompt-parity check passed with no mismatches
(`adapter_prompt_parity.mismatches = []`, training records found for both adapters). Model-size assert:
Qwen3.5-9B+adapter 8,982,901,248 and Mistral-7B+adapter 7,289,966,592 parameters, under the 1.5e10
decomposer ceiling (arm logs).

**Adapters** (Drive `thesis-colab-runs/session.md`, hashed on Colab before launch):
- mistral_ft: exp-026 `runs/exp-026/20260920_024535/adapter/adapter_model.safetensors`, from the backup
  archive, sha256 `4712e64bf3b6971f28346b689b478633cd16586767f55a0c6bf2662dc6926258`, 83,946,192 B.
- qwen_ft: exp-036 `MyDrive/thesis-exp-036/runs/exp-036/train/20261127_053354/adapter/adapter_model.safetensors`,
  sha256 `64181335b31dec5e9c2959a668c9d2c2784f54255314855f01fd89de8275fb0a`, 58,230,048 B.

## Environment deviation: the notebook was patched headless

The run used `notebooks/exp-039_metaqa_colab.ipynb` at e6fd804 with three cell edits, made only so it could
run unattended through nbconvert (diff of the executed notebook against the committed one; no other cell
differs and no cell errored):
1. cell 2: `drive.mount(...)` replaced by an assert that `/content/drive/MyDrive` is already mounted;
2. cell 5: after `pip install -r requirements.txt`, an extra
   `pip install -q torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128`,
   the same environment fix that exp-037 needed after its attempt-1 model-import failure;
3. cell 6: `HF_TOKEN` taken from the environment instead of `google.colab.userdata`.

The repo code and configs are unchanged (clean tree at e6fd804), and every arm ran in the same patched
environment, so the paired comparisons are unaffected. Item 2 is a dependency version outside
`requirements.txt`; it is recorded here and not in a committed config.

## Results (strict compile mode = primary; `metrics.json` → `per_arm`, n = 250 per hop)

EM (95% CI) and compiled share:

| arm | 1-hop EM | 2-hop EM | 3-hop EM | compiled 1 / 2 / 3 |
|---|---|---|---|---|
| oracle (ceiling) | 0.936 [0.904, 0.964] | 1.000 | 1.000 | 1.000 / 1.000 / 1.000 |
| qwen_prompted | 0.488 [0.424, 0.548] | 0.628 [0.568, 0.688] | 0.812 [0.764, 0.860] | 0.588 / 0.672 / 0.828 |
| mistral_prompted | 0.420 [0.360, 0.484] | 0.624 [0.564, 0.684] | 0.688 [0.632, 0.744] | 0.488 / 0.736 / 0.748 |
| mistral_ft (exp-026) | 0.016 [0.004, 0.032] | 0.000 | 0.000 | 0.036 / 0.000 / 0.000 |
| qwen_ft (exp-036) | 0.016 [0.004, 0.032] | 0.000 | 0.000 | 0.016 / 0.000 / 0.000 |

The oracle equals the pre-run CPU measurement at 4f72f76 (1-hop 0.936, 2- and 3-hop 1.000).

Lenient compile mode (secondary): EM identical to strict in every cell; repaired items 1 (qwen_prompted
2-hop), 6 (qwen_prompted 3-hop), 4 (mistral_prompted 3-hop), 0 elsewhere (`lenient_em`).

## Primary family: exact McNemar on EM, fine-tune vs prompting, per hop, Holm m = 6

All six are significant after Holm, and all six favour **prompting** (`metrics.json` → `comparisons`):

| pair | hop | EM ft − prompted | discordant (ft only : prompted only) | Holm p |
|---|---|---|---|---|
| mistral_ft vs mistral_prompted | 1 | −0.404 | 1 : 102 | 2.05e-29 |
| | 2 | −0.624 | 0 : 156 | 6.57e-47 |
| | 3 | −0.688 | 0 : 172 | 1.67e-51 |
| qwen_ft vs qwen_prompted | 1 | −0.472 | 0 : 118 | 1.20e-35 |
| | 2 | −0.628 | 0 : 157 | 4.38e-47 |
| | 3 | −0.812 | 0 : 203 | 9.33e-61 |

Jaccard differences match in sign and size (paired bootstrap CIs exclude 0 in all six). EM restricted to
items both arms compiled has n = 7 (Mistral 1-hop), n = 4 (Qwen 1-hop) and n = 0 elsewhere, so it says
nothing.

## What the numbers are and are not

The fine-tuned arms fail at **compile**, not at execution: compile-fail reasons for the adapter arms are
`unsupported_template` and `cannot_infer_relation` only (e.g. qwen_ft 3-hop 248 + 2 of 250). Their
decompositions are in the MuSiQue training form `entity >> relation` (`>>` appears in 696/750 mistral_ft
and 736/750 qwen_ft decompositions, and in 0/750 for either prompted arm), which the strict MetaQA compiler
does not parse. So the primary result measures "a MuSiQue-format adapter, run without few-shot examples,
against a compiler built for natural MetaQA wording": that is what ADR 0045 pre-registered, and it is the
headline. It does not show whether the adapter's decompositions are semantically worse.

Cost per query (mean prompt + completion tokens, latency, from `results.json`): qwen_prompted 236.8 + 23.6,
3.43 s; mistral_prompted 249.8 + 30.5, 2.93 s; mistral_ft 109.6 + 15.6, 2.49 s; qwen_ft 110.5 + 14.2,
3.41 s. The adapter arms' prompts are shorter because they carry no few-shot block.

## Follow-up

PR #78 (exp-043, ADR 0049) re-compiles these stored decompositions with a compiler repaired only for
mechanical parse failures, rules frozen gold-blind before scoring. Its numbers are exp-043's, post-hoc and
owner-requested; they do not replace this strict result. The four `results.json` exp-043 uses are byte-identical to the
Drive files here (sha256: qwen_prompted `e822c8e8…016a`, mistral_prompted `779997c5…079f`, mistral_ft
`65ad540c…1645`, qwen_ft `7efad1b8…ef62`).
