# 0050 — exp-044: two small decomposers of different families on the same tasks

- **Status:** accepted. The lead decided this on 2026-12-09, under Jahid's free hand on technical work. The items below are the implementer's conventions under that brief, and Jahid may reverse them.
- **Date:** 2026-12-09.
- **Context:** Jahid, 2026-12-09: "Train/fine-tune really small models, maybe two, as a check: two other small fine-tuned models on the same tasks. Let's get more results to present." Every fine-tune result so far is on a 7-9B base: exp-026 on Mistral-7B, exp-036 on Qwen3.5-9B. The prompting size line runs from 7B to 14B (exp-020/021/022/027). Nothing below 7B has been run on the v2 pipeline.

## Decision

1. **The models: Qwen/Qwen2.5-1.5B-Instruct and HuggingFaceTB/SmolLM2-1.7B-Instruct.** Both are pinned at the hub revisions recorded in `experiments/exp-044/run_config.json`, and the notebook refuses if the hub's main has moved.
   - **Qwen2.5-1.5B** extends the Qwen2.5 size line downwards, with family, prompt file and chat template held.
   - **SmolLM2-1.7B** is a different family at a similar size.

   Both are Apache-2.0, ungated, ~1.5-1.7B parameters, and far under every ceiling. No `configs/model_limits.json` change is needed; the ceiling is still asserted at every load.

   Not chosen:
   - **Llama-3.2-1B/3B-Instruct and gemma-2-2b-it:** gated. Whether the Colab token has accepted their licences cannot be checked from the laptop, and a refusal would surface only after setup.
   - **Phi-3.5-mini-instruct (3.8B):** its fused `qkv_proj` / `gate_up_proj` would force a second change, to `lora.target_modules`.
   - **Qwen2.5-0.5B / 3B:** the same family again. Two families answer the "check" better than two Qwen sizes.
2. **One factor moves: the base model (`--model`).** Each new model folder is a byte-copy of `qwen2_5_7b_instruct`: prompt files, chat-template split, generation, few-shot k and post-processing. Only `model_name`, `model_id` and `notes` differ, which is tested. The commands are:
   - **Training:** exp-026's command plus `--model`, as exp-036 did.
   - **Prompting:** exp-021's command with the small model, so the arm is unguided, 4-bit, and few-shot from exp-014's size2000_imbalanced artifact.
   - **MetaQA:** exp-039's commands. The fine-tuned arm uses the same model's exp-044 adapter.
3. **No hyperparameter needed a change.**
   - Every target module name exists in both architectures (Qwen2, Llama).
   - max_length 1024 fits.
   - bf16 QLoRA runs on any Ampere+ GPU.
   - Prompt plus max_new_tokens stays far below SmolLM2's 8k context (CPU check with the real tokenizers: longest logged prompt 708 tokens).

   What comes with the model is recorded, not adjusted:
   - trainable LoRA counts (derived 18.46M / 18.09M vs exp-026's 41.9M);
   - Qwen2.5's hub `repetition_penalty 1.1`, as in exp-021/022;
   - SmolLM2's default system line, which never fires because the prompt always supplies a system message.
4. **Fine-tune evaluation:**
   - **4-bit is primary.** It is precision-matched to the 4-bit prompting arm, exp-036's reason (ADR 0044).
   - **fp16, exp-026's exact protocol, is secondary.** It runs last, and its failure costs nothing else.
5. **Families (ADR 0036), fixed before any run:**
   - **MuSiQue, per model:** ft_4bit vs prompted, with families F1 overall (7) and F2 per hop (21), exp-036's shape. There is no pooled family across models, because each model is its own question.
   - **MetaQA:** ft vs prompted per hop, exact McNemar on strict EM, one Holm family of 6. This is exp-039's shape and config, with only the arm names changed.
   - **Context pairs:** uncorrected, each with its confound named.
   - **Placement beside the 7-14B arms:** descriptive.
6. **Gates.**
   - **Structural checks block:** rows, hashes, commit, model_id, precision, anchors and adapter parity.
   - **Output health blocks only for a numerically broken run:** more than 25% empty rows, or more than 1% rows with a run of `!`. Rows at max_new_tokens are reported and never block. This differs from exp-041's 1% empty / 5% at-cap limits on purpose: small models are expected to fail more often in those ways, and those failures are part of what is measured. Both limits are arbitrary and stated as such.
   - **Canaries:** 20 rows before each model's first decode and before each full adapter evaluation.
7. **Shared GPU.** The free-VRAM gates are 7 GiB for training, 6 GiB for fp16 decoding and 4 GiB for 4-bit decoding. They are estimates plus a margin; the run measures the real peaks. They let exp-044 run beside exp-041 on one L4. The notebook waits and retries when a step is refused for memory.
8. **The Break re-score is the lead's step on contabo**, in exp-035's venv. It is not run in the notebook, which has no spaCy and runs CPU-heavy GED slowly. It uses exp-042's settings and is descriptive.

## Consequences

- The thesis gets two more fine-tune-vs-prompting readings, on a second size class and a third family. It also gets a clean one-factor size point on the Qwen2.5 line (1.5B vs 7B prompting).
- A small-model result says nothing about 7B+ by itself. Any "the gain holds across sizes" wording has to rest on per-model verdicts, read side by side, not on a test across models. No difference-of-differences family is declared, unlike exp-036's F3.
- No Qwen2.5-7B fine-tune exists, so there is no fine-tuned size contrast within one family.

## Alternatives considered

- **A gated Llama-3.2 model as the second family.** Rejected because of the token risk; see item 1.
- **fp16 as the primary fine-tune evaluation (exp-026's protocol).** Rejected: the prompting arms are 4-bit, and exp-036 set the precision-matched precedent.
- **One pooled Holm family across both models.** Rejected for the same reason ADR 0047 gives: it answers "is anything significant", not "does the gain appear on this model".
