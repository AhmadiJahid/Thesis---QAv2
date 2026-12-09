#!/usr/bin/env bash
# exp-043: post-hoc mechanical compile repair of exp-039's STORED MetaQA decompositions (ADR 0049).
# CPU only, no decoding. Run from the repo root of a clean checkout with the data folder next to
# the clone (docs/compute.md) holding metaqa/kb.txt and metaqa/eval250 (exp-039's run.sh eval_set).
#
#   bash experiments/exp-043/run.sh <step>
#
# steps:
#   check_inputs  the four arms' decomposer results.json from the exp-039 Colab run must sit at
#                 runs/exp-043/inputs/<arm>/results.json with the sha256 pinned below
#   before        the UNCHANGED strict compile-execute on the stored decompositions (reproduces exp-039)
#   oracle        exp-039's oracle (gold-like decompositions, CPU) through the same strict run
#   repair        write the repaired copy of each arm (only items with no answer set are touched)
#   after         the UNCHANGED strict compile-execute on the repaired copy
#   report        BEFORE vs AFTER per arm / hop / split, families, repair counts
#   all           every step in order
set -euo pipefail
PY=${PY:-python}
R=runs/exp-043
ARMS="qwen_prompted mistral_prompted mistral_ft qwen_ft"
declare -A SHA=(
  [qwen_prompted]=e822c8e8ea3c6f28fca35ffd2c30de7e1f535455e783692abe4bff7a4121016a
  [mistral_prompted]=779997c52d0bb99e1b958373ea09b03e67723d8619802acd07a039cf7397bec8
  [mistral_ft]=65ad540c93f4ee3c5478ab81f0a0275f78d44a200521366bd1120b3fde28af1e
  [qwen_ft]=7efad1b89dfefc20fb7664fb0d60aaf0bd52cbc7ae52a2d22eaf70c6bb48ef62
)
log() { echo "[exp-043 $(date -Iseconds)] $*"; }

preflight() {
  local dirty
  dirty=$(git status --porcelain --untracked-files=no)
  if [ -n "$dirty" ]; then echo "refusing: tracked files differ from the commit (Gate 2):" >&2; echo "$dirty" >&2; exit 2; fi
  log "git $(git rev-parse HEAD) (clean)"
}

ce() {  # $1 predictions, $2 run dir
  if [ -f "$2/metaqa_e2e_metrics.json" ]; then log "already complete: $2"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config metaqa_compile_execute_eval250.json \
    --predictions "$1" --run-dir "$2" --seed 42
}

check_inputs() {
  for a in $ARMS; do
    f=$R/inputs/$a/results.json
    [ -f "$f" ] || { echo "missing $f (fetch it from the exp-039 Drive run)" >&2; exit 2; }
    got=$(sha256sum "$f" | cut -d' ' -f1)
    [ "$got" = "${SHA[$a]}" ] || { echo "$f: sha256 $got != pinned ${SHA[$a]}" >&2; exit 2; }
  done
  log "inputs match the pinned sha256s"
}

step() {
  case "$1" in
    check_inputs) check_inputs ;;
    before) preflight; check_inputs; for a in $ARMS; do ce "$R/inputs/$a/results.json" "$R/before/$a/ce"; done ;;
    oracle)
      preflight
      [ -f "$R/before/oracle/gold_path/gold_like_decompositions_natural.json" ] || \
        $PY scripts/metaqa_gold_path_check.py --config metaqa_gold_path_check_eval250.json --run-dir "$R/before/oracle/gold_path"
      ce "$R/before/oracle/gold_path/gold_like_decompositions_natural.json" "$R/before/oracle/ce" ;;
    repair)
      preflight; check_inputs
      for a in $ARMS; do
        $PY scripts/exp043_repair_predictions.py --predictions "$R/inputs/$a/results.json" \
          --before-ce "$R/before/$a/ce" --out "$R/after/$a/predictions/results.json"
      done ;;
    after) preflight; for a in $ARMS; do ce "$R/after/$a/predictions/results.json" "$R/after/$a/ce"; done ;;
    report)
      preflight
      args=()
      for a in $ARMS; do args+=(--arm "$a=$R/before/$a/ce,$R/after/$a/ce"); done
      $PY scripts/exp043_report.py "${args[@]}" --oracle "$R/before/oracle/ce" \
        --dev-split experiments/exp-043/dev_split.json --out experiments/exp-043/metrics.json ;;
    *) echo "usage: $0 {check_inputs|before|oracle|repair|after|report|all}" >&2; exit 2 ;;
  esac
}

if [ "${1:-}" = all ]; then
  for s in check_inputs before oracle repair after report; do step "$s"; done
else
  step "${1:-}"
fi
