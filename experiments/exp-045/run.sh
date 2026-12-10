#!/usr/bin/env bash
# exp-045 (ADR 0051): raise MetaQA 1-hop answer EM of the prompted Qwen3.5-9B arm with two
# gold-blind fixes, on exp-039's 750-question eval250 set (seed 42, strict compile-execute).
#   A  exp-043 qwen_prompted after its frozen mechanical repair (stored files, the reference)
#   B  A + the frozen entity normaliser (configs/metaqa_entity_normaliser.json)         CPU
#   C  re-decode with the single_lookup_v1 prompt variant + exp-043's frozen repair     GPU decode, CPU rest
#   D  C + the frozen entity normaliser                                                 CPU
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-045/run.sh <step>
#
# steps (laptop unless marked Colab):
#   check_inputs  arm A's stored files at runs/exp-045/inputs/{A,A_ce} (copied from exp-043's
#                 runs/exp-043/after/qwen_prompted/{predictions,ce}) match the pinned sha256s; kb.txt too
#   exemplars     fetch MetaQA qa_train.txt (pinned mirror), assert the few-shot pool is train-only and
#                 disjoint from eval250 and the vanilla test split -> experiments/exp-045/exemplar_provenance.json
#   arm_b         strict compile-execute + entity normaliser on A's repaired predictions -> runs/exp-045/B/ce
#   eval_set      (Colab) exp-039's 250/hop set: fetch, draw, refuse unless = the committed manifest
#   smoke_c       (Colab, GPU) 6 questions (2/hop) through the variant decode + strict compile-execute;
#                 exit 3 unless every row has few_shot_source similarity and the guarantee already_present/swapped
#   decode_c      (Colab, GPU) the 750-question variant decode (resumable) + gate + sha256
#   repair_c      strict compile-execute of C's decode (BEFORE), then exp-043's frozen repair of its
#                 non-executed items -> runs/exp-045/C/predictions/results.json
#   after_cd      strict compile-execute of the repaired C (arm C) and with the normaliser (arm D)
#   report        scripts/exp045_report.py over every arm present -> experiments/exp-045/metrics.json
#   cpu_now       check_inputs arm_b report (what runs before the GPU decode)
#   cpu_after_gpu check_inputs repair_c after_cd report (after runs/exp-045/C/decomposer is copied back)
#
# A finished compile-execute or decode is never redone; an interrupted decode resumes.
# Exit 3 = a gate failed; exit 4 = not enough FREE VRAM (nothing started). PY defaults to "python".
set -euo pipefail
PY=${PY:-python}
R=runs/exp-045
DATA=${DATA_ROOT:-../thesis-qav2-data}
MIRROR=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
KB_SHA=9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af
A_PRED_SHA=7b1eb053940f708089f8be6f61b5c2e3c5c505a06bd0ede32244415c6837f4bd   # exp-043 config_snapshot repaired_predictions_sha256
declare -A A_CE_SHA=(
  [success]=0a4c56b92a9c0f30f3fd0f5cea89722e41f88c01a3f2b72c26978c19473a436c
  [compile_fail]=251aa20386632808a9790b3e88f9edc1692c2ecd767f22aa068036d4fd09578b
  [exec_fail]=0b783328119d0bf29bce5687d191162c1777ae5f3ec71a2dcd3e4a337e99d106
  [answer_details]=f698d279ea4f0c4264ccb313065f1d71262f6330500bc63facea98b32d7452a5
)
VARIANT_CFG=decomposer_metaqa_eval250_single_lookup.json
VRAM_GIB=10   # Qwen3.5-9B 4-bit + e5-small; exp-039 sampled 12.8 GiB whole-GPU peak on an L4 (estimate + margin)

log() { echo "[exp-045 $(date -Iseconds)] $*"; }
sha() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }

preflight() {
  local dirty
  dirty=$(git status --porcelain --untracked-files=no)
  if [ -n "$dirty" ]; then echo "refusing: tracked files differ from the commit (Gate 2):" >&2; echo "$dirty" >&2; exit 2; fi
  log "git $(git rev-parse HEAD) (clean)"
}
launch_clean() {  # a GPU job's snapshot must record git.dirty=false: untracked files count too
  local dirty
  dirty=$(git status --porcelain)
  if [ -n "$dirty" ]; then echo "refusing to launch: working tree not clean (untracked included):" >&2; echo "$dirty" >&2; exit 2; fi
}
vram_gate() {
  local q total used
  q=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1) || { echo "nvidia-smi failed - no GPU?" >&2; exit 4; }
  total=${q%%,*}; used=${q##*,}
  if ! awk -v t="$total" -v u="$used" -v n="$VRAM_GIB" 'BEGIN { exit !((t - u) / 1024 >= n) }'; then
    echo "refusing $1: not enough free VRAM (need >= $VRAM_GIB GiB); nothing was started" >&2; exit 4
  fi
  log "free VRAM OK for $1"
}
need_kb() { [ "$(sha "$DATA/metaqa/kb.txt")" = "$KB_SHA" ] || { echo "metaqa/kb.txt sha256 mismatch / missing" >&2; exit 2; }; }
need_eval_set() {
  for h in 1 2 3; do
    [ -f "$DATA/metaqa/eval250/refined_${h}hop.txt" ] || { echo "eval set missing: run '$0 eval_set' first" >&2; exit 2; }
  done
}

ce() {  # $1 config, $2 predictions, $3 run dir
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config "$1" --predictions "$2" --run-dir "$3" --seed 42
}

check_inputs() {
  need_kb; need_eval_set
  [ -f "$R/inputs/A/results.json" ] && [ -f "$R/inputs/A/config.json" ] || {
    echo "missing $R/inputs/A/{results,config}.json: copy exp-043's runs/exp-043/after/qwen_prompted/predictions/" >&2; exit 2; }
  [ "$(sha "$R/inputs/A/results.json")" = "$A_PRED_SHA" ] || { echo "$R/inputs/A/results.json sha256 != pinned" >&2; exit 2; }
  for f in "${!A_CE_SHA[@]}"; do
    p=$R/inputs/A_ce/analysis/$f.json
    [ -f "$p" ] || { echo "missing $p: copy exp-043's runs/exp-043/after/qwen_prompted/ce/" >&2; exit 2; }
    [ "$(sha "$p")" = "${A_CE_SHA[$f]}" ] || { echo "$p sha256 != pinned ${A_CE_SHA[$f]}" >&2; exit 2; }
  done
  log "arm A inputs, kb.txt and the eval set match the pins"
}

c_run_dir() {  # the one decode dir of arm C
  local dirs n
  dirs=$(find "$R/C/decomposer" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort)
  n=$(printf '%s' "$dirs" | grep -c . || true)
  [ "$n" -le 1 ] || { echo "$R/C/decomposer holds $n run dirs; keep exactly one" >&2; exit 2; }
  printf '%s' "$dirs"
}

decode_gate() {  # $1 run dir; structural checks of the arm C decode, written next to it
  $PY - "$1" "$(git rev-parse HEAD)" <<'PYEOF'
import json, sys
from collections import Counter
d, commit = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{d}/config.json", encoding="utf-8"))
rows = json.load(open(f"{d}/results.json", encoding="utf-8"))
met = json.load(open(f"{d}/metrics.json", encoding="utf-8"))
per_hop = Counter(r["hop_count"] for r in rows)
empty = sum(1 for r in rows if not (r.get("decomposition") or "").strip())
checks = {
    "rows_750": len(rows) == 750 and dict(per_hop) == {1: 250, 2: 250, 3: 250},
    "commit": cfg["git"]["commit"] == commit, "clean_tree": cfg["git"].get("dirty") is False,
    "model_id": cfg["model_id"] == "Qwen/Qwen3.5-9B", "quantization_4bit": cfg["quantization"] == "4bit",
    "unguided": cfg["guided"] is False and all(r["prompt_hop_count"] is None for r in rows),
    "variant_prompt": cfg["prompt_file"] == "prompt_unguided_single_lookup.md"
                      and cfg.get("prompt_variant", {}).get("name") == "single_lookup_v1",
    "pool_disjoint": cfg.get("prompt_variant_pool_overlap", {}).get("overlap") == 0,
    "similarity_few_shot": all(r["few_shot_source"] == "similarity" for r in rows),
    "ceiling_asserted": bool(met["model_size"]["ceiling_asserted"]), "not_dry_run": met.get("dry_run") is False,
    "not_all_empty": empty < len(rows),
}
out = {"ok": all(checks.values()), "checks": checks, "rows_empty": empty,
       "rows_at_max_new_tokens": sum(1 for r in rows if r.get("hit_max_new_tokens")),
       "single_step_guarantee": dict(Counter(r.get("few_shot_single_step_guarantee") for r in rows)),
       "step_lines_per_hop": {h: dict(Counter(r["step_lines"] for r in rows if r["hop_count"] == h)) for h in (1, 2, 3)}}
json.dump(out, open(f"{d}/../../decode_gate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["ok"] else 3)
PYEOF
}

case "${1:-}" in
  check_inputs) check_inputs ;;
  exemplars)
    preflight
    for h in 1 2 3; do
      f="$DATA/metaqa/vanilla_mirror/${h}-hop/vanilla/qa_train.txt"
      if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "$MIRROR/${h}-hop/vanilla/qa_train.txt"; fi
    done
    $PY scripts/exp045_exemplar_check.py --out experiments/exp-045/exemplar_provenance.json ;;
  arm_b) preflight; check_inputs; ce metaqa_compile_execute_eval250_entnorm.json "$R/inputs/A/results.json" "$R/B/ce" ;;
  eval_set)
    preflight
    for h in 1 2 3; do
      f="$DATA/metaqa/vanilla_mirror/${h}-hop/vanilla/qa_test.txt"
      if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "$MIRROR/${h}-hop/vanilla/qa_test.txt"; fi
    done
    mkdir -p "$R"
    $PY scripts/build_metaqa_eval_set.py --manifest "$R/eval_set_manifest.json"
    $PY - "$R/eval_set_manifest.json" experiments/exp-039/eval_set_manifest.json <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for d in (a, b):
    d.pop("created_utc", None)
if a != b:
    sys.exit("drawn eval set differs from the committed experiments/exp-039/eval_set_manifest.json")
print("eval set identical to exp-039's committed manifest")
PYEOF
    ;;
  smoke_c)
    preflight; need_kb; need_eval_set; launch_clean; vram_gate smoke_c
    rm -rf "$R/smoke"
    $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$VARIANT_CFG" \
      --seed 42 --quantization 4bit --sample-size 2 --output-root "$R/smoke/decomposer"
    $PY scripts/run_metaqa_compile_execute.py --config metaqa_compile_execute_eval250.json \
      --predictions "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" --run-dir "$R/smoke/ce" \
      --seed 42 --allow-unpinned-eval-set
    $PY - "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
assert len(rows) == 6, len(rows)
for r in rows:
    print(r["hop_count"], r.get("few_shot_source"), r.get("few_shot_single_step_guarantee"), "|", r["question"], "=>", (r["decomposition"] or "").replace("\n", " // "))
# the variant's few-shot path must be the similarity ranking with the single-step guarantee applied
bad = [(r["question"], r.get("few_shot_source"), r.get("few_shot_single_step_guarantee")) for r in rows
       if r.get("few_shot_source") != "similarity"
       or r.get("few_shot_single_step_guarantee") not in ("already_present", "swapped")]
if bad:
    print(f"smoke gate: {len(bad)}/6 rows not on the similarity path with the single-step guarantee: {bad}", file=sys.stderr)
    sys.exit(3)
assert any((r["decomposition"] or "").strip() for r in rows), "every smoke row is empty"
PYEOF
    ;;
  decode_c)
    preflight; need_kb; need_eval_set
    mkdir -p "$R/C/decomposer"
    d=$(c_run_dir)
    if [ -n "$d" ] && [ -f "$d/results.json" ]; then
      log "decode already complete: $d"
    elif [ -n "$d" ] && [ -f "$d/resume_key.json" ]; then
      launch_clean; vram_gate decode_c; log "resuming $d"
      $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$VARIANT_CFG" \
        --seed 42 --quantization 4bit --resume "$d"
    elif [ -n "$d" ]; then
      echo "$d is neither complete nor resumable" >&2; exit 2
    else
      launch_clean; vram_gate decode_c; log "decode C"
      $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$VARIANT_CFG" \
        --seed 42 --quantization 4bit --output-root "$R/C/decomposer"
    fi
    d=$(c_run_dir)
    decode_gate "$d"
    s=$(sha "$d/results.json"); echo "$s  $d/results.json" > "$R/C/results.sha256"
    log "arm C results.json sha256 $s" ;;
  repair_c)
    preflight; need_kb
    d=$(c_run_dir); [ -n "$d" ] && [ -f "$d/results.json" ] || { echo "no finished arm C decode under $R/C/decomposer" >&2; exit 2; }
    [ -f "$R/C/results.sha256" ] && [ "$(sha "$d/results.json")" = "$(cut -d' ' -f1 "$R/C/results.sha256")" ] \
      || { echo "$d/results.json does not match $R/C/results.sha256 (copied back intact?)" >&2; exit 2; }
    ce metaqa_compile_execute_eval250.json "$d/results.json" "$R/C/before_ce"
    [ -f "$R/C/predictions/results.json" ] || $PY scripts/exp043_repair_predictions.py \
      --predictions "$d/results.json" --before-ce "$R/C/before_ce" --out "$R/C/predictions/results.json" ;;
  after_cd)
    preflight; need_kb
    ce metaqa_compile_execute_eval250.json "$R/C/predictions/results.json" "$R/C/ce"
    ce metaqa_compile_execute_eval250_entnorm.json "$R/C/predictions/results.json" "$R/D/ce" ;;
  report)
    preflight
    args=(--arm "A=$R/inputs/A_ce")
    for a in B C D; do [ -f "$R/$a/ce/metaqa_e2e_metrics.json" ] && args+=(--arm "$a=$R/$a/ce"); done
    $PY scripts/exp045_report.py "${args[@]}" --out experiments/exp-045/metrics.json ;;
  cpu_now) for s in check_inputs arm_b report; do bash "$0" "$s"; done ;;
  cpu_after_gpu) for s in check_inputs repair_c after_cd report; do bash "$0" "$s"; done ;;
  *) echo "usage: $0 {check_inputs|exemplars|arm_b|eval_set|smoke_c|decode_c|repair_c|after_cd|report|cpu_now|cpu_after_gpu}" >&2; exit 2 ;;
esac
