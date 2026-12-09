# exp-038 — choices log (ADR 0042 item 6)

Every choice Claude makes in this experiment goes here, **before** the stage it affects runs.
Each entry needs: the date, who chose (model id, in whose terminal), which files were read
(with their Drive path), what was chosen, and why. Where a choice departs from the
pre-registered default rule (`src/weight_space.py::select_candidate`, thresholds in
`configs/exp038_weight_space.json`), say so and say why. Never edit an entry after the stage it
governs has run; add a new one instead.

Claude's role in choosing was approved by Jahid on 2026-11-27 (ADR 0042, "Decided by Jahid").
`choice.json` is committed exactly once: a second commit makes `freeze` refuse.

## Pause 1 — after `directions` (sweep candidates)

**2026-12-09, ~07:50 UTC. Chosen by claude-opus-5-5, in Jahid's Claude Code session (run unattended on his instruction; Claude's role per ADR 0042).**

**Read** (Colab `/content/exp038/`, mirrored to `MyDrive/thesis-exp038/`): `directions_table.md`,
`directions_summary.json`, `candidates.json` (sha256 `a2a8e041f5410bfd0d19ba1f91a9aa3ad780116930c9fe5b71d5d2e4ad86393f`),
`locate_locate.done.json`, `locate_val_select.done.json`. `locate_val_confirm.done.json` was not read.
Run: Colab NVIDIA L4, branch `exp-038-run` at d4d4fd3; attempt 2 (attempt 1 stopped at `locate` on an
import error, peft 0.20 vs Colab's torchao 0.10; torchao was uninstalled, nothing else changed).

**What the statistics say.**
- Baseline (unedited merged exp-026) on locate, 1,200 train rows: hop-count EM 0.837; hop-4 0.648 with
  under-decomposition 0.348 (139/400), hop-3 under 0.100, hop-2 under 0.008. On val_select (300): hop-4
  hop-count EM 0.67, under 0.31. The target behaviour (premature stops at depth) is present on train rows.
- Boundary labels on locate: 2,208 continue_needed, 1,004 correct_stop, 182 premature_stop, 15/14 late.
  Strata j=2 and j=3 are used for both directions; j=1 (3 positives) and j≥4 are not.
- `stop_vs_continue` separates almost perfectly from the middle of the network on: val AUROC 0.985 at L12,
  ≥ 0.996 from L15, 1.000 at L26–L31. Its norm relative to the residual is 0.49–0.59 from L15.
- `premature_vs_correct_stop` barely separates: val AUROC 0.49–0.61 at every layer (best 0.611 at L17).
  The model's residual stream at a stop boundary carries little that tells a premature stop from a
  correct one. That is itself a result, and it predicts these edits will do little beyond length.
- Cosine between the two directions is small (|cos| ≤ 0.35, ≈ 0 at L15–L16, −0.2 to −0.3 at L26–L31).

**Choice: keep every proposed candidate, add two.** The proposal (top 3 layers by val AUROC within
L2–L28; α ∈ {0.5, 1.0}; o_proj, down_proj, embed_tokens in all layers; two act-add diagnostics; EOS
biases −0.5…−6; final-norm ×0.6 sanity check) is kept unchanged. Added: `orth_stop_vs_continue_L16_a0.5`
and `orth_stop_vs_continue_L16_a1.0` (same matrices, all layers).

**Why.** For `stop_vs_continue`, AUROC is saturated (≥ 0.996) from L15 to L28, so the "top 3 by AUROC"
rule picks L26–L28 on ties at 0.999–1.000, not on evidence that those layers are better. Late layers are
where the residual stream most directly encodes the next token; a stop boundary's next token is EOS, so a
late-layer stop direction is likely close to the EOS read-out direction, and removing it would be close to
the EOS-logit-bias control by construction. A mid-network layer that already separates at 0.998 (L16,
relative norm 0.49, cosine ≈ 0 with the premature direction) is the more plausible place for an abstract
"plan is complete" feature, which is what ADR 0042 sets out to remove. Adding it costs two val_select
decodes and touches no held-out data. The default selection rule (`select_candidate`) is unchanged; it now
chooses among 14 orthogonalisation edits instead of 12, all on val_select (train rows), so the pinned 600
stay untouched. No direction, layer range, α, matrix set, control or threshold is otherwise changed.

The override is `experiments/exp-038/candidates_override.json`: the proposed list, byte-identical when
rebuilt (sha256 above), plus the two L16 entries placed after the other `stop_vs_continue` edits.

## Pause 2 — after the val_select sweep (the edit and the length-matched control)

_Not yet reached._
