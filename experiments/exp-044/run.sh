#!/usr/bin/env bash
# exp-044: two small decomposers of different families (Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct)
# through exp-026's fine-tune, exp-020/021's prompting and exp-039's MetaQA protocols, ONE factor
# changed: the base model (--model). Plan: experiments/exp-044/run_config.json; ADR 0050.
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (musique +
# metaqa parts) and these stored runs restored under runs/:
# pool_sweep/pools/size2000_imbalanced_trial0_poolseed42/pool.jsonl, exp-014/retrieval/s2_pinned600_imbalanced_rerank_top5.jsonl
# (comparators for `compare`: exp-032/exp-0{15,20,21,22,26,27}/eval, exp-036/eval_{4bit,fp16}).
#
#   bash experiments/exp-044/run.sh <step> [model]
#   model = qwen2_5_1_5b_instruct | smollm2_1_7b_instruct
#
# steps, in the order the notebook runs them:
#   canary <model>           20-row decode of the prompting command (environment, download, template) + gate
#   prompted <model>         MuSiQue prompting, full 600, 4-bit, few-shot + gate + evaluator
#   train <model>            exp-026's train_lora.py command with --model + training gate
#   ft4 <model>              20-row canary with the adapter, then full 600 at 4-bit (PRIMARY) + gate + evaluator
#   metaqa_eval_set          exp-039's 250/hop MetaQA set (fetch, draw, refuse unless = the committed manifest) (CPU)
#   metaqa_prompted <model>  MetaQA 750, 4-bit, few-shot from the MetaQA pool + gate + compile-execute strict/lenient
#   metaqa_ft <model>        MetaQA 750, 4-bit, this model's exp-044 adapter, --no-few-shot + gate + compile-execute
#   ft16 <model>             20-row canary, then full 600 at fp16 (SECONDARY, exp-026's exact protocol) + gate + evaluator
#   metaqa_report            scripts/metaqa_arm_report.py over the exp-044 MetaQA arms (CPU)
#   compare                  experiments/exp-044/compare.py -> experiments/exp-044/compare_metrics.json (CPU)
#   break_rescore            scripts/break_hg_rescore.py (CPU, NOT in the notebook: contabo, exp-035's venv)
#
# A finished step is never redone; an interrupted decode resumes (run_decomposer.py --resume); an
# interrupted training restarts from step 0. Exit 3 = a gate failed; exit 4 = not enough FREE VRAM
# (another job holds the GPU), nothing was started - re-run the step later.
# PY defaults to "python"; the notebook sets PY to its Python 3.13.9 venv.
set -euo pipefail
PY=${PY:-python}
R=runs/exp-044
DATA=${DATA_ROOT:-../thesis-qav2-data}
RETR=runs/exp-014/retrieval/s2_pinned600_imbalanced_rerank_top5.jsonl
RETR_SHA=3f95c7dc18c14fc6bea3473f1be5c0d7fb21b7b2f2b2a1175dbfaebb5092fdb0
POOL=runs/pool_sweep/pools/size2000_imbalanced_trial0_poolseed42/pool.jsonl
POOL_SHA=cc3646625d759a1b58179b18c25f83d255db24f05acc08b666985af2e58d6646
KB_SHA=9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af
MIRROR=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
MODELS="qwen2_5_1_5b_instruct smollm2_1_7b_instruct"

# Free-VRAM gates in GiB (run_config.json gpu.free_vram_gate_gib; estimates + margin, see there).
VRAM_TRAIN=7
VRAM_FP16=6
VRAM_4BIT=4

log() { echo "[exp-044 $(date -Iseconds)] $*"; }
sha() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }

check_model() {
  case " $MODELS " in *" ${1:-} "*) ;; *) echo "model must be one of: $MODELS" >&2; exit 2 ;; esac
}

preflight() {  # tracked files equal the commit; inputs are the pinned ones
  local dirty
  dirty=$(git status --porcelain --untracked-files=no)
  if [ -n "$dirty" ]; then
    echo "refusing: tracked files differ from the commit (Gate 2 - runs come from committed code):" >&2
    echo "$dirty" >&2; exit 2
  fi
  COMMIT=$(git rev-parse HEAD); log "git $COMMIT (clean)"
}
preflight_musique() {
  preflight
  [ "$(sha "$RETR")" = "$RETR_SHA" ] || { echo "retrieval artifact sha256 mismatch / missing" >&2; exit 2; }
  [ "$(sha "$POOL")" = "$POOL_SHA" ] || { echo "pool sha256 mismatch / missing" >&2; exit 2; }
}
preflight_metaqa() {
  preflight
  [ "$(sha "$DATA/metaqa/kb.txt")" = "$KB_SHA" ] || { echo "metaqa/kb.txt sha256 mismatch / missing" >&2; exit 2; }
  for h in 1 2 3; do
    [ -f "$DATA/metaqa/eval250/refined_${h}hop.txt" ] || { echo "MetaQA eval set missing: run '$0 metaqa_eval_set' first" >&2; exit 2; }
  done
  [ -f "$R/metaqa_eval_set_ok" ] || { echo "MetaQA eval set not verified against the manifest: run '$0 metaqa_eval_set'" >&2; exit 2; }
}

# Before any GPU job LAUNCHES: the full `git status --porcelain` (untracked files count), the
# definition src/run_artifacts.py uses for git.dirty, which the gates require false.
launch_clean() {
  local dirty
  dirty=$(git status --porcelain)
  if [ -n "$dirty" ]; then
    echo "refusing to launch: the working tree is not clean, untracked files included (the run snapshot" >&2
    echo "would record git.dirty=true and the gate would fail afterwards):" >&2
    echo "$dirty" >&2; exit 2
  fi
}

# Refuse BEFORE loading a model when total - used < this step's need (the GPU may be shared).
vram_gate() {  # $1 GiB needed, $2 label
  local q total used
  q=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -n 1) \
    || { echo "nvidia-smi failed - no GPU?" >&2; exit 4; }
  total=${q%%,*}; used=${q##*,}
  if ! awk -v t="$total" -v u="$used" -v n="$1" 'BEGIN { exit !((t - u) / 1024 >= n) }'; then
    awk -v t="$total" -v u="$used" -v n="$1" -v l="$2" 'BEGIN { printf "refusing %s: %.1f GiB free on the GPU (%.1f total, %.1f in use by other processes), need >= %s GiB. Nothing was started; re-run this step when the GPU is free.\n", l, (t-u)/1024, t/1024, u/1024, n }' >&2
    exit 4
  fi
  log "free VRAM OK for $2 ($(( (total - used) / 1024 )) GiB free, need $1)"
}

vram_for() { case "$1" in none) echo "$VRAM_FP16" ;; *) echo "$VRAM_4BIT" ;; esac; }

# The decoder command per task (model, precision and role-specific flags are appended).
dec_musique() { echo components/decomposer/run_decomposer.py --model "$1" --config decomposer_musique.json --condition unguided --seed 42; }
dec_metaqa() { echo components/decomposer/run_decomposer.py --model "$1" --config decomposer_metaqa_eval250.json --seed 42; }

completed_train() {  # $1 model -> the one completed training dir (metrics.json + adapter), if any
  local d
  for d in "$R/$1/train"/*/; do
    [ -f "${d}metrics.json" ] && [ -f "${d}adapter/adapter_model.safetensors" ] && echo "${d%/}"
  done 2>/dev/null || true
}

adapter_of() {  # $1 model -> adapter dir; refuses without a passed training gate
  local t
  [ -f "$R/$1/train_gate.json" ] && grep -q '"ok": true' "$R/$1/train_gate.json" \
    || { echo "$1 has no passed training gate - run: run.sh train $1" >&2; exit 2; }
  t=$(completed_train "$1")
  [ "$(printf '%s\n' "$t" | grep -c .)" -eq 1 ] || { echo "expected one completed training dir for $1, got: $t" >&2; exit 2; }
  echo "$t/adapter"
}

train() {
  local m=$1 done_dirs d
  check_model "$m"; preflight_musique
  done_dirs=$(completed_train "$m")
  if [ -z "$done_dirs" ]; then
    mkdir -p "$R/$m/train" "$R/$m/train_incomplete"
    for d in "$R/$m/train"/*/; do [ -d "$d" ] && mv "$d" "$R/$m/train_incomplete/"; done
    launch_clean; vram_gate "$VRAM_TRAIN" "training $m"
    log "train $m (exp-026's command with --model $m)"
    $PY components/decomposer/train_lora.py --arm pool_2000_imbalanced --model "$m" --quantization 4bit --seed 42 \
      --output-root "$R/$m/train"
    done_dirs=$(completed_train "$m")
  fi
  [ "$(printf '%s\n' "$done_dirs" | grep -c .)" -eq 1 ] || { echo "expected one completed training dir, got: $done_dirs" >&2; exit 2; }
  $PY experiments/exp-044/gates.py train --run-dir "$done_dirs" --model "$m" --commit "$COMMIT" \
    --out "$R/$m/train_gate.json" || { echo "TRAIN GATE FAILED $m - do not evaluate" >&2; exit 3; }
  log "trained $m: $done_dirs"
}

# decode_full <task> <model> <arm dir> <role> <precision> [extra args...]
# One run dir under <arm dir>/decomposer: complete -> skipped; resumable -> resumed; else fresh.
decode_full() {
  local task=$1 m=$2 arm=$3 role=$4 prec=$5; shift 5
  local root="$arm/decomposer" dirs n cmd
  if [ "$task" = musique ]; then cmd=$(dec_musique "$m"); else cmd=$(dec_metaqa "$m"); fi
  [ "$task" = musique ] && set -- "$@" --retrieval-input "$RETR"
  mkdir -p "$root"
  dirs=$(find "$root" -mindepth 1 -maxdepth 1 -type d | sort)
  n=$(printf '%s' "$dirs" | grep -c . || true)
  if [ "$n" -gt 1 ]; then echo "$root holds $n run dirs; keep exactly one" >&2; exit 2; fi
  if [ "$n" -eq 1 ] && [ -f "$dirs/results.json" ]; then log "decode already complete: $dirs"
  elif [ "$n" -eq 1 ] && [ -f "$dirs/resume_key.json" ]; then
    launch_clean; vram_gate "$(vram_for "$prec")" "decode $root"; log "resuming $dirs"
    $PY $cmd --quantization "$prec" "$@" --resume "$dirs"
  elif [ "$n" -eq 1 ]; then echo "$dirs is neither complete nor resumable" >&2; exit 2
  else
    launch_clean; vram_gate "$(vram_for "$prec")" "decode $root"; log "decode $root"
    $PY $cmd --quantization "$prec" "$@" --output-root "$root"
  fi
  dirs=$(find "$root" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  $PY experiments/exp-044/gates.py decode --run-dir "$dirs" --model "$m" --task "$task" --kind full --role "$role" \
    --precision "$prec" --commit "$COMMIT" --out "$arm/decode_gate.json" \
    || { echo "DECODE GATE FAILED ($root) - not scored" >&2; exit 3; }
  RESULTS="$dirs/results.json"
}

evaluate_musique() {  # $1 arm dir (after decode_full)
  if [ -f "$1/eval/eval_metrics.json" ]; then log "eval already complete: $1/eval"
  else $PY scripts/musique_decompositions_evaluator.py --predictions "$RESULTS" --run-dir "$1/eval" \
         --out-prefix eval --seed 42; fi
}

compile_execute() {  # $1 arm dir (after decode_full); STRICT = primary (ADR 0045 item 7), LENIENT = secondary
  if [ -f "$1/ce/metaqa_e2e_metrics.json" ]; then log "compile-execute (strict) already complete: $1/ce"
  else $PY scripts/run_metaqa_compile_execute.py --config metaqa_compile_execute_eval250.json \
         --predictions "$RESULTS" --run-dir "$1/ce" --seed 42; fi
  if [ -f "$1/ce_lenient/metaqa_e2e_metrics.json" ]; then log "compile-execute (lenient) already complete: $1/ce_lenient"
  else $PY scripts/run_metaqa_compile_execute.py --config metaqa_compile_execute_eval250_lenient.json \
         --predictions "$RESULTS" --run-dir "$1/ce_lenient" --seed 42; fi
}

# canary <name> <model> <role> <precision> [extra args...]: 20 MuSiQue rows, own dir, must pass the gate.
canary() {
  local name=$1 m=$2 role=$3 prec=$4; shift 4
  local c="$R/$m/canary_$name" d
  if [ -f "$c/gate.json" ] && grep -q '"ok": true' "$c/gate.json"; then log "canary $m/$name already passed"; return; fi
  launch_clean; vram_gate "$(vram_for "$prec")" "canary $m/$name"
  rm -rf "$c"; mkdir -p "$c"
  log "canary $m/$name (20 rows; not an experiment arm)"
  $PY $(dec_musique "$m") --quantization "$prec" "$@" --retrieval-input "$RETR" --sample-size 20 \
    --allow-unpinned-eval-set --output-root "$c/decomposer"
  d=$(find "$c/decomposer" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  $PY experiments/exp-044/gates.py decode --run-dir "$d" --model "$m" --task musique --kind canary --role "$role" \
    --precision "$prec" --commit "$COMMIT" --out "$c/gate.json" || { echo "CANARY FAILED ($m/$name)" >&2; exit 3; }
}

ft_eval() {  # $1 model, $2 precision (4bit|none), $3 arm name
  local m=$1 prec=$2 name=$3 adapter
  check_model "$m"; preflight_musique
  adapter=$(adapter_of "$m")
  if [ ! -f "$R/$m/$name/eval/eval_metrics.json" ]; then
    canary "$name" "$m" adapter "$prec" --adapter "$adapter" --no-few-shot
  fi
  decode_full musique "$m" "$R/$m/$name" adapter "$prec" --adapter "$adapter" --no-few-shot
  evaluate_musique "$R/$m/$name"
  log "done $m $name"
}

metaqa_eval_set() {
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
  date -Iseconds > "$R/metaqa_eval_set_ok"
}

case "${1:-}" in
  canary) check_model "${2:-}"; preflight_musique; canary prompted "$2" prompted 4bit ;;
  prompted)
    check_model "${2:-}"; preflight_musique
    decode_full musique "$2" "$R/$2/prompted" prompted 4bit
    evaluate_musique "$R/$2/prompted" ;;
  train) check_model "${2:-}"; train "$2" ;;
  ft4) ft_eval "${2:-}" 4bit ft_4bit ;;
  ft16) ft_eval "${2:-}" none ft_fp16 ;;
  metaqa_eval_set) metaqa_eval_set ;;
  metaqa_prompted)
    check_model "${2:-}"; preflight_metaqa
    decode_full metaqa "$2" "$R/$2/metaqa_prompted" prompted 4bit
    compile_execute "$R/$2/metaqa_prompted" ;;
  metaqa_ft)
    check_model "${2:-}"; preflight_metaqa
    ad=$(adapter_of "$2")
    decode_full metaqa "$2" "$R/$2/metaqa_ft" adapter 4bit --adapter "$ad" --no-few-shot
    compile_execute "$R/$2/metaqa_ft" ;;
  metaqa_report)
    preflight
    args=()
    for m in $MODELS; do
      for a in prompted ft; do
        d="$R/$m/metaqa_$a"
        [ -f "$d/ce/metaqa_e2e_metrics.json" ] && args+=(--arm "${m}_$a=$d/ce")
        [ -f "$d/ce_lenient/metaqa_e2e_metrics.json" ] && args+=(--arm-lenient "${m}_$a=$d/ce_lenient")
      done
    done
    [ "${#args[@]}" -gt 0 ] || { echo "no finished MetaQA arm" >&2; exit 2; }
    $PY scripts/metaqa_arm_report.py --config metaqa_arm_report_exp044.json "${args[@]}" --run-dir "$R/metaqa_report" ;;
  compare) preflight; $PY experiments/exp-044/compare.py ;;
  break_rescore)
    preflight
    $PY scripts/break_hg_rescore.py --config configs/break_hg_rescore_exp044.json --run-dir "$R/break_rescore"
    if [ -f "$R/qwen2_5_1_5b_instruct/ft_fp16/eval/eval_per_item.json" ] && [ -f "$R/smollm2_1_7b_instruct/ft_fp16/eval/eval_per_item.json" ]; then
      $PY scripts/break_hg_rescore.py --config configs/break_hg_rescore_exp044_fp16.json --run-dir "$R/break_rescore_fp16"
    else
      log "fp16 Break re-score skipped: an fp16 per-item file is missing (secondary arm; failed gate or not run)"
    fi ;;
  *) echo "usage: $0 {canary|prompted|train|ft4|metaqa_prompted|metaqa_ft|ft16 <model>|metaqa_eval_set|metaqa_report|compare|break_rescore}" >&2; exit 2 ;;
esac
