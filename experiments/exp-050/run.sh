#!/usr/bin/env bash
# exp-050 (ADR 0056): R2 = exp-046's relation classifier R (ADR 0052 item 6) with its training lines doubled by their
# MetaQA NTM train versions (same labels by line alignment), applied as a frozen fallback exactly like R, to stored
# repaired-arm decodes. CPU only (contabo torch venv). No decode.
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-050/run.sh <step>
#
# steps:
#   build      R2 from MetaQA TRAIN only (scripts/exp050_build_r2.py; reproduces exp-046's labels and R head first).
#              Its outputs (head, classifier config, summary) are committed - the FREEZE - before any step below.
#   inputs     copy (never link) the stored repaired predictions of each set into $R/inputs/<s>/results.json (sha256
#              pinned) and the stored per-item dumps of each set's repaired and exp-046 R arms into
#              $R/baseline/<s>_{repaired,r}/analysis (the report checks their pins and committed counts):
#                ntm    exp-048 NTM repaired          (EXP048_RUNS, default ~/thesis-exp046/exp048/runs/exp-048)
#                van    exp-043 A = exp-046 input A   (EXP046_RUNS, default ~/thesis-exp046/Thesis---QAv2/runs/exp-046)
#                fresh  exp-047 fresh repaired        (EXP047_RUNS, default ~/thesis-exp046/exp047/runs/exp-047)
#   identity   flag off and R unchanged: strict compile-execute of each set's repaired predictions with the base
#              kg-eval config must reproduce the stored repaired dumps, and with metaqa_kg_eval_r.json the stored R
#              dumps (line-ending-blind sha256); exit 3 otherwise
#   arms       R2 on each set: --kg-eval-config metaqa_kg_eval_r2.json on the repaired predictions
#   report     scripts/exp050_report.py -> experiments/exp-050/metrics.json (+ .tables.md)
#   all        inputs identity arms report
#
# Every eval-set step refuses unless R2's head and config hash to the pins below (fixed at the freeze) and the code that
# applies a fallback equals exp-046's merge commit. Exit 2 = missing / mismatched input or dirty tree; exit 3 = a gate
# failed. PY defaults to "python". On contabo (in tmux):
#   cd ~/thesis-exp046/exp050 && PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-050/run.sh all
set -euo pipefail
PY=${PY:-python}
R=runs/exp-050
SETS=(ntm van fresh)
declare -A CE_CFG=([ntm]=metaqa_compile_execute_ntm250.json [van]=metaqa_compile_execute_eval250.json
  [fresh]=metaqa_compile_execute_fresh250.json)
declare -A PRED_SHA=(
  [ntm]=90a7e0cace88cc555869c4fba899993cecebbd9491a53b33179d174b875602db
  [van]=7b1eb053940f708089f8be6f61b5c2e3c5c505a06bd0ede32244415c6837f4bd
  [fresh]=bbb5568c3a0779ee4aaa6162d6f69d4ec6bb65b5fdf4eff7ad6fd70fc527d3ba
)
E48=${EXP048_RUNS:-$HOME/thesis-exp046/exp048/runs/exp-048}
E46=${EXP046_RUNS:-$HOME/thesis-exp046/Thesis---QAv2/runs/exp-046}
E47=${EXP047_RUNS:-$HOME/thesis-exp046/exp047/runs/exp-047}
declare -A PRED_SRC=([ntm]=$E48/repaired/predictions/results.json [van]=$E46/inputs/A/results.json
  [fresh]=$E47/repaired/predictions/results.json)
declare -A REP_SRC=([ntm]=$E48/repaired/ce/analysis [van]=$E46/inputs/stored/A_ce/analysis
  [fresh]=$E47/repaired/ce/analysis)
declare -A R_SRC=([ntm]=$E48/exp046_r/ce/analysis [van]=$E46/arms/A+R/analysis [fresh]=$E47/exp046_r/ce/analysis)
# the freeze (ADR 0056 item 1): R2's head and its classifier config
R2_HEAD=experiments/exp-050/relation_head_r2.json
R2_CFG=configs/metaqa_relation_classifier_exp050.json
R2_HEAD_SHA=d1a79e16773633fe0b9430506d5fd631b6b831bd66f0a809d2c8152378075471
# exp-046 (ADR 0052) as merged to main (PR #87): R, its kg-eval config and the code that applies a fallback
EXP046_FROZEN=7f9841a817a8657caed019d2f975f74bc2de4c3e
EXP046_FILES=(configs/metaqa_kg_eval.json configs/metaqa_kg_eval_r.json configs/metaqa_relation_classifier_exp046.json
  experiments/exp-046/relation_head.json scripts/metaqa_step_fallback.py scripts/evaluate_decompositions.py
  scripts/run_metaqa_compile_execute.py)

log() { echo "[exp-050 $(date -Iseconds)] $*"; }
sha() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }
sha_lf() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" "$1"; }
preflight() {
  local dirty; dirty=$(git status --porcelain --untracked-files=no)
  if [ -n "$dirty" ]; then echo "refusing: tracked files differ from the commit (Gate 2):" >&2; echo "$dirty" >&2; exit 2; fi
  log "git $(git rev-parse HEAD) (clean)"
}
frozen() {  # R2 = the freeze; fallback code and R = exp-046's merge commit
  [ "$R2_HEAD_SHA" != "__R2_HEAD_SHA__" ] || { echo "R2 is not frozen yet (run build, commit, pin R2_HEAD_SHA)" >&2; exit 3; }
  [ "$(sha "$R2_HEAD")" = "$R2_HEAD_SHA" ] || { echo "refusing: $R2_HEAD sha256 != frozen $R2_HEAD_SHA" >&2; exit 3; }
  $PY -c "import json,sys;sys.exit(json.load(open('$R2_CFG'))['head_sha256']!='$R2_HEAD_SHA')" \
    || { echo "refusing: $R2_CFG does not pin $R2_HEAD_SHA" >&2; exit 3; }
  git cat-file -e "${EXP046_FROZEN}^{commit}" 2>/dev/null \
    || { echo "exp-046 merge commit $EXP046_FROZEN not in this clone (git fetch origin)" >&2; exit 2; }
  if ! git diff --quiet "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}"; then
    echo "refusing: exp-046's fallback code / R differ from $EXP046_FROZEN:" >&2
    git diff --stat "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}" >&2; exit 3
  fi
  log "R2 head = $R2_HEAD_SHA; fallback code and R = $EXP046_FROZEN"
}
need_pred() {  # $1 set
  local p="$R/inputs/$1/results.json"
  [ -f "$p" ] || { echo "missing $p (run '$0 inputs')" >&2; exit 2; }
  [ "$(sha "$p")" = "${PRED_SHA[$1]}" ] || { echo "$p sha256 != pinned ${PRED_SHA[$1]}" >&2; exit 2; }
}
ce() {  # $1 eval-set config, $2 predictions, $3 run dir, $4 kg-eval config
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config "$1" --predictions "$2" --run-dir "$3" --seed 42 --kg-eval-config "$4"
}
same_dumps() {  # $1 new analysis dir, $2 stored analysis dir
  local f rc=0
  for f in success compile_fail exec_fail; do
    if [ "$(sha_lf "$1/$f.json")" = "$(sha_lf "$2/$f.json")" ]; then log "identical: $1/$f.json"
    else echo "IDENTITY FAILED: $1/$f.json vs $2/$f.json" >&2; rc=3; fi
  done
  return $rc
}

case "${1:-}" in
  build) preflight; $PY scripts/exp050_build_r2.py ;;
  inputs)
    for s in "${SETS[@]}"; do
      p="$R/inputs/$s/results.json"
      if [ ! -f "$p" ]; then mkdir -p "$(dirname "$p")"; cp "${PRED_SRC[$s]}" "$p"; log "copied ${PRED_SRC[$s]} -> $p"; fi
      need_pred "$s"
      for pair in "${s}_repaired=${REP_SRC[$s]}" "${s}_r=${R_SRC[$s]}"; do
        name=${pair%%=*}; src=${pair#*=}; dst="$R/baseline/$name/analysis"
        if [ -f "$dst/success.json" ] && [ -f "$dst/compile_fail.json" ] && [ -f "$dst/exec_fail.json" ]; then
          log "already present: $dst"; continue
        fi
        [ -f "$src/success.json" ] || { echo "missing stored dumps $src" >&2; exit 2; }
        mkdir -p "$dst"; cp "$src/success.json" "$src/compile_fail.json" "$src/exec_fail.json" "$dst/"
        log "copied $src -> $dst"
      done
    done ;;
  identity)
    preflight; frozen
    rc=0
    for s in "${SETS[@]}"; do
      need_pred "$s"
      ce "${CE_CFG[$s]}" "$R/inputs/$s/results.json" "$R/identity/${s}_repaired" metaqa_kg_eval.json
      ce "${CE_CFG[$s]}" "$R/inputs/$s/results.json" "$R/identity/${s}_r" metaqa_kg_eval_r.json
      same_dumps "$R/identity/${s}_repaired/analysis" "$R/baseline/${s}_repaired/analysis" || rc=3
      same_dumps "$R/identity/${s}_r/analysis" "$R/baseline/${s}_r/analysis" || rc=3
    done
    exit $rc ;;
  arms)
    preflight; frozen
    for s in "${SETS[@]}"; do
      need_pred "$s"
      ce "${CE_CFG[$s]}" "$R/inputs/$s/results.json" "$R/arms/${s}_r2" metaqa_kg_eval_r2.json
    done ;;
  report)
    preflight; frozen
    args=()
    for s in "${SETS[@]}"; do
      [ -f "$R/arms/${s}_r2/metaqa_e2e_metrics.json" ] && args+=(--arm "${s}_r2=$R/arms/${s}_r2")
      for b in repaired r; do
        [ -f "$R/baseline/${s}_$b/analysis/success.json" ] && args+=(--baseline "${s}_$b=$R/baseline/${s}_$b/analysis")
      done
    done
    $PY scripts/exp050_report.py "${args[@]}" --out experiments/exp-050/metrics.json ;;
  all) for st in inputs identity arms report; do bash "$0" "$st"; done ;;
  *) echo "usage: $0 {build|inputs|identity|arms|report|all}" >&2; exit 2 ;;
esac
