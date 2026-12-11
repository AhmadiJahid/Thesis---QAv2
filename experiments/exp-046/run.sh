#!/usr/bin/env bash
# exp-046 (ADR 0052): MetaQA compiler coverage on stored predictions - T (train-derived step templates)
# and R (relation classifier fallback), CPU only, exp-039's 750-question eval250 set, strict, seed 42.
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-046/run.sh <step>
#
# steps:
#   check_inputs  stored inputs copied (never linked) into runs/exp-046/inputs/ match the pinned sha256s:
#                 exp039_qwen_prompted/results.json (exp-043 inputs), A/results.json (exp-043 AFTER),
#                 C/results.json (exp-045 C repaired), stored/{exp039_qwen_prompted_ce,A_ce,C_ce,D_ce,oracle_ce}
#   build         labels + T + R from MetaQA TRAIN only (scripts/exp046_build_step_models.py all; R needs torch)
#   identity      flag-off: re-run the strict compile-execute on every stored input with the base configs and
#                 require all four analysis dumps byte-identical to the stored ones (exit 3 otherwise)
#   arms          the 9 declared arms: {A,C,D} x {T,R,TR}
#   report        scripts/exp046_report.py -> experiments/exp-046/metrics.json / metrics.tables.md
#   all           check_inputs identity arms report
# Exit 2 = missing/mismatched input or dirty tree; exit 3 = a gate failed. PY defaults to "python".
set -euo pipefail
PY=${PY:-python}
R=runs/exp-046
I=$R/inputs
declare -A SHA=(
  [exp039_qwen_prompted/results.json]=e822c8e8ea3c6f28fca35ffd2c30de7e1f535455e783692abe4bff7a4121016a
  [A/results.json]=7b1eb053940f708089f8be6f61b5c2e3c5c505a06bd0ede32244415c6837f4bd
  [C/results.json]=73f22cb8f438a4ce74d9a7c1980da1f9a1097e8612a9091a2ce4e809428a462a
  [stored/A_ce/analysis/success.json]=0a4c56b92a9c0f30f3fd0f5cea89722e41f88c01a3f2b72c26978c19473a436c
  [stored/A_ce/analysis/compile_fail.json]=251aa20386632808a9790b3e88f9edc1692c2ecd767f22aa068036d4fd09578b
  [stored/A_ce/analysis/exec_fail.json]=0b783328119d0bf29bce5687d191162c1777ae5f3ec71a2dcd3e4a337e99d106
  [stored/A_ce/analysis/answer_details.json]=f698d279ea4f0c4264ccb313065f1d71262f6330500bc63facea98b32d7452a5
)
log() { echo "[exp-046 $(date -Iseconds)] $*"; }
sha() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }
# sha256 with CRLF -> LF: the stored dumps were written on Windows (text mode, CRLF); a Linux run writes LF.
# The laptop re-run is byte-identical (raw sha); on Linux the gate compares this line-ending-blind hash.
sha_lf() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n')).hexdigest())" "$1"; }
preflight() {
  local dirty; dirty=$(git status --porcelain --untracked-files=no)
  if [ -n "$dirty" ]; then echo "refusing: tracked files differ from the commit (Gate 2):" >&2; echo "$dirty" >&2; exit 2; fi
  log "git $(git rev-parse HEAD) (clean)"
}
ce() {  # $1 kg-eval config, $2 predictions, $3 run dir
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config metaqa_compile_execute_eval250.json --kg-eval-config "$1" \
    --predictions "$2" --run-dir "$3" --seed 42
}
check_inputs() {
  for f in "${!SHA[@]}"; do
    [ -f "$I/$f" ] || { echo "missing $I/$f (copy it; see experiments/exp-046/README.md)" >&2; exit 2; }
    [ "$(sha "$I/$f")" = "${SHA[$f]}" ] || { echo "$I/$f sha256 != pinned ${SHA[$f]}" >&2; exit 2; }
  done
  for d in exp039_qwen_prompted_ce C_ce D_ce oracle_ce; do
    [ -f "$I/stored/$d/analysis/success.json" ] || { echo "missing $I/stored/$d/analysis" >&2; exit 2; }
  done
  log "inputs match the pins"
}
same_dumps() {  # $1 new ce dir, $2 stored ce dir
  local f
  for f in success compile_fail exec_fail answer_details; do
    [ "$(sha_lf "$1/analysis/$f.json")" = "$(sha_lf "$2/analysis/$f.json")" ] || { echo "IDENTITY FAILED: $1 $f.json" >&2; return 1; }
    [ "$(sha "$1/analysis/$f.json")" = "$(sha "$2/analysis/$f.json")" ] && b=bytes || b=line-endings-only
    log "identical ($b): $1/analysis/$f.json"
  done
}
# input name -> predictions, base kg-eval config, stored run
pred() { case $1 in A) echo "$I/A/results.json" ;; C|D) echo "$I/C/results.json" ;; esac; }
kgbase() { case $1 in A|C) echo metaqa_kg_eval ;; D) echo metaqa_kg_eval_entnorm ;; esac; }

case "${1:-}" in
  check_inputs) check_inputs ;;
  build) preflight; $PY scripts/exp046_build_step_models.py all ;;
  identity)
    preflight; check_inputs
    ce metaqa_kg_eval.json "$I/exp039_qwen_prompted/results.json" "$R/identity/exp039_qwen_prompted"
    ce metaqa_kg_eval.json "$I/A/results.json" "$R/identity/A"
    ce metaqa_kg_eval.json "$I/C/results.json" "$R/identity/C"
    ce metaqa_kg_eval_entnorm.json "$I/C/results.json" "$R/identity/D"
    ok=0
    same_dumps "$R/identity/exp039_qwen_prompted" "$I/stored/exp039_qwen_prompted_ce" || ok=3
    same_dumps "$R/identity/A" "$I/stored/A_ce" || ok=3
    same_dumps "$R/identity/C" "$I/stored/C_ce" || ok=3
    same_dumps "$R/identity/D" "$I/stored/D_ce" || ok=3
    exit $ok ;;
  arms)
    preflight; check_inputs
    for i in A C D; do for f in t r tr; do
      ce "$(kgbase $i)_$f.json" "$(pred $i)" "$R/arms/$i+${f^^}"
    done; done ;;
  report)
    preflight
    args=(--arm "A=$I/stored/A_ce" --arm "C=$I/stored/C_ce" --arm "D=$I/stored/D_ce")
    for i in A C D; do for f in T R TR; do args+=(--arm "$i+$f=$R/arms/$i+$f"); done; done
    $PY scripts/exp046_report.py "${args[@]}" --oracle "$I/stored/oracle_ce" --out experiments/exp-046/metrics.json ;;
  all) for s in check_inputs identity arms report; do bash "$0" "$s"; done ;;
  *) echo "usage: $0 {check_inputs|build|identity|arms|report|all}" >&2; exit 2 ;;
esac
