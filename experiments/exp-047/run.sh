#!/usr/bin/env bash
# exp-047 (ADR 0053): generalisation check of the frozen MetaQA fixes on a FRESH 250/hop sample of the
# official vanilla test split, disjoint from exp-039's eval250 (seed 47; configs/metaqa_eval_set_fresh250.json).
# The decode is exp-039's qwen_prompted, unchanged except the question file (configs/decomposer_metaqa_fresh250.json).
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-047/run.sh <step>
#
# steps (laptop unless marked Colab):
#   eval_set          fetch the 3 vanilla qa_test.txt files (pinned mirror revision; the builder checks their
#                     sha256), draw the fresh set, refuse unless it equals experiments/exp-047/eval_set_manifest.json,
#                     then the overlap checks (0 lines / 0 texts with eval250, 0 few-shot pool questions)
#   smoke             (Colab, GPU) 6 questions (2/hop) through exp-039's qwen_prompted decode + strict compile-execute;
#                     exit 3 unless every row is on the similarity few-shot path (not an arm)
#   decode            (Colab, GPU) the 750-question decode (resumable) + gate (settings = exp-039's qwen_prompted
#                     snapshot, experiments/exp-039/run_configs/qwen_prompted.json) + sha256
#   oracle            gold-like decompositions (CPU) -> strict compile-execute: the fresh set's KB ceiling
#   ce_raw            strict compile-execute of the raw decode                      (= the exp-039 analogue)
#   repair            exp-043's frozen repair (ADR 0049) of ce_raw's non-executed items
#   ce_repaired       strict compile-execute of the repaired predictions            (= the exp-043 analogue)
#   ce_repaired_norm  the same + exp-045's frozen entity normaliser (ADR 0051)     (= the exp-045 arm B analogue)
#   ce_exp046         PLACEHOLDER for exp-046's frozen compiler fixes: filled in by the lead once exp-046 merges
#   report            scripts/exp047_report.py -> experiments/exp-047/metrics.json (+ .tables.md)
#   cpu_after_gpu     ce_raw repair ce_repaired ce_repaired_norm oracle report  (after runs/exp-047/decode is copied back)
#
# A finished compile-execute or decode is never redone; an interrupted decode resumes.
# Exit 3 = a gate failed; exit 4 = not enough FREE VRAM (nothing started). PY defaults to "python".
set -euo pipefail
PY=${PY:-python}
R=runs/exp-047
DATA=${DATA_ROOT:-../thesis-qav2-data}
MIRROR=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
KB_SHA=9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af
DECODE_CFG=decomposer_metaqa_fresh250.json
CE_CFG=metaqa_compile_execute_fresh250.json
CE_NORM_CFG=metaqa_compile_execute_fresh250_entnorm.json
VRAM_GIB=10   # as exp-045: Qwen3.5-9B 4-bit + e5-small; exp-039 sampled 12.8 GiB whole-GPU peak on an L4

log() { echo "[exp-047 $(date -Iseconds)] $*"; }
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
need_fresh_set() {
  for h in 1 2 3; do
    [ -f "$DATA/metaqa/fresh250/refined_${h}hop.txt" ] || { echo "fresh set missing: run '$0 eval_set' first" >&2; exit 2; }
  done
  # the files must be the committed draw, and disjoint from eval250 and the few-shot pool (refuses otherwise)
  mkdir -p "$R"
  $PY scripts/exp047_overlap_check.py --out "$R/overlap_checks.json" > /dev/null
  log "fresh set = committed manifest; 0 overlap with eval250 and the few-shot pool"
}

ce() {  # $1 config, $2 predictions, $3 run dir
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config "$1" --predictions "$2" --run-dir "$3" --seed 42
}

decode_dir() {  # the one decode dir
  local dirs n
  dirs=$(find "$R/decode/decomposer" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort)
  n=$(printf '%s' "$dirs" | grep -c . || true)
  [ "$n" -le 1 ] || { echo "$R/decode/decomposer holds $n run dirs; keep exactly one" >&2; exit 2; }
  printf '%s' "$dirs"
}
need_decode() {  # -> the finished decode's results.json, checked against the sha256 written at decode time
  local d; d=$(decode_dir)
  [ -n "$d" ] && [ -f "$d/results.json" ] || { echo "no finished decode under $R/decode/decomposer" >&2; exit 2; }
  [ -f "$R/decode/results.sha256" ] && [ "$(sha "$d/results.json")" = "$(cut -d' ' -f1 "$R/decode/results.sha256")" ] \
    || { echo "$d/results.json does not match $R/decode/results.sha256 (copied back intact?)" >&2; exit 2; }
  printf '%s' "$d/results.json"
}

decode_gate() {  # $1 run dir, $2 data root; the decode's settings must equal exp-039 qwen_prompted's recorded snapshot
  $PY - "$1" "$(git rev-parse HEAD)" experiments/exp-039/run_configs/qwen_prompted.json "$2" <<'PYEOF'
import json, sys
from collections import Counter
d, commit, ref_path, data = sys.argv[1:5]
cfg = json.load(open(f"{d}/config.json", encoding="utf-8"))
ref = json.load(open(ref_path, encoding="utf-8"))
rows = json.load(open(f"{d}/results.json", encoding="utf-8"))
met = json.load(open(f"{d}/metrics.json", encoding="utf-8"))
same = ("model", "model_id", "prompt_style", "prompt_file", "prompt_sha256", "guided", "seed", "sample_size", "hops",
        "few_shot_exemplar_hop_count", "few_shot_ordering", "questions_format", "quantization", "adapter",
        "no_few_shot", "embed_model", "embed_model_id", "generation", "generation_overrides", "loader", "few_shot",
        "post_process", "step_parser", "few_shot_self_exclusion")
diff = {k: (cfg.get(k), ref.get(k)) for k in same if cfg.get(k) != ref.get(k)}
for k in ("mode", "k"):
    if cfg["retrieval"].get(k) != ref["retrieval"].get(k):
        diff[f"retrieval.{k}"] = (cfg["retrieval"].get(k), ref["retrieval"].get(k))
if cfg["hop_source"].get("source") != ref["hop_source"].get("source"):
    diff["hop_source.source"] = (cfg["hop_source"].get("source"), ref["hop_source"].get("source"))
qs = []
for h in (1, 2, 3):
    qs += [ln.strip() for ln in open(f"{data}/metaqa/fresh250/refined_{h}hop.txt", encoding="utf-8") if ln.strip()]
per_hop = Counter(r["hop_count"] for r in rows)
empty = sum(1 for r in rows if not (r.get("decomposition") or "").strip())
checks = {
    "rows_750": len(rows) == 750 and dict(per_hop) == {1: 250, 2: 250, 3: 250},
    "questions_are_fresh_set": sorted(r["question"] for r in rows) == sorted(qs),
    "fresh_questions_key": cfg["questions_template_key"] == "metaqa_fresh250_questions_template",
    "settings_equal_exp039_qwen_prompted": not diff,
    "no_prompt_variant": "prompt_variant" not in cfg,
    "commit": cfg["git"]["commit"] == commit, "clean_tree": cfg["git"].get("dirty") is False,
    "unguided": cfg["guided"] is False and all(r["prompt_hop_count"] is None for r in rows),
    "similarity_few_shot": all(r["few_shot_source"] == "similarity" for r in rows),
    "ceiling_asserted": bool(met["model_size"]["ceiling_asserted"]), "not_dry_run": met.get("dry_run") is False,
    "not_all_empty": empty < len(rows),
}
out = {"ok": all(checks.values()), "checks": checks, "settings_diff_vs_exp039": {k: list(v) for k, v in diff.items()},
       "rows_empty": empty, "rows_at_max_new_tokens": sum(1 for r in rows if r.get("hit_max_new_tokens")),
       "step_lines_per_hop": {h: dict(Counter(r["step_lines"] for r in rows if r["hop_count"] == h)) for h in (1, 2, 3)}}
json.dump(out, open(f"{d}/../../decode_gate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["ok"] else 3)
PYEOF
}

case "${1:-}" in
  eval_set)
    preflight
    for h in 1 2 3; do
      f="$DATA/metaqa/vanilla_mirror/${h}-hop/vanilla/qa_test.txt"
      if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "$MIRROR/${h}-hop/vanilla/qa_test.txt"; fi
    done
    mkdir -p "$R"
    $PY scripts/build_metaqa_eval_set.py --config metaqa_eval_set_fresh250.json --manifest "$R/eval_set_manifest.json"
    $PY - "$R/eval_set_manifest.json" experiments/exp-047/eval_set_manifest.json <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for d in (a, b):
    d.pop("created_utc", None)
if a != b:
    sys.exit("drawn fresh set differs from the committed experiments/exp-047/eval_set_manifest.json")
print("fresh set identical to the committed manifest")
PYEOF
    need_fresh_set ;;
  smoke)
    preflight; need_kb; need_fresh_set; launch_clean; vram_gate smoke
    rm -rf "$R/smoke"
    $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$DECODE_CFG" \
      --seed 42 --quantization 4bit --sample-size 2 --output-root "$R/smoke/decomposer"
    $PY scripts/run_metaqa_compile_execute.py --config "$CE_CFG" \
      --predictions "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" --run-dir "$R/smoke/ce" \
      --seed 42 --allow-unpinned-eval-set
    $PY - "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
assert len(rows) == 6, len(rows)
for r in rows:
    print(r["hop_count"], r.get("few_shot_source"), "|", r["question"], "=>", (r["decomposition"] or "").replace("\n", " // "))
# exp-039's few-shot path: e5-small similarity over the KB-masked MetaQA pool, on every row
bad = [(r["question"], r.get("few_shot_source")) for r in rows if r.get("few_shot_source") != "similarity"]
if bad:
    print(f"smoke gate: {len(bad)}/6 rows not on the similarity few-shot path: {bad}", file=sys.stderr)
    sys.exit(3)
assert any((r["decomposition"] or "").strip() for r in rows), "every smoke row is empty"
PYEOF
    ;;
  decode)
    preflight; need_kb; need_fresh_set
    mkdir -p "$R/decode/decomposer"
    d=$(decode_dir)
    if [ -n "$d" ] && [ -f "$d/results.json" ]; then
      log "decode already complete: $d"
    elif [ -n "$d" ] && [ -f "$d/resume_key.json" ]; then
      launch_clean; vram_gate decode; log "resuming $d"
      $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$DECODE_CFG" \
        --seed 42 --quantization 4bit --resume "$d"
    elif [ -n "$d" ]; then
      echo "$d is neither complete nor resumable" >&2; exit 2
    else
      launch_clean; vram_gate decode; log "decode (exp-039 qwen_prompted settings, fresh set)"
      $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$DECODE_CFG" \
        --seed 42 --quantization 4bit --output-root "$R/decode/decomposer"
    fi
    d=$(decode_dir)
    decode_gate "$d" "$DATA"
    s=$(sha "$d/results.json"); echo "$s  $d/results.json" > "$R/decode/results.sha256"
    log "decode results.json sha256 $s" ;;
  oracle)
    preflight; need_kb; need_fresh_set
    [ -f "$R/oracle/gold_path/gold_like_decompositions_natural.json" ] || \
      $PY scripts/metaqa_gold_path_check.py --config metaqa_gold_path_check_fresh250.json --run-dir "$R/oracle/gold_path"
    ce "$CE_CFG" "$R/oracle/gold_path/gold_like_decompositions_natural.json" "$R/oracle/ce" ;;
  ce_raw)
    preflight; need_kb; need_fresh_set
    p=$(need_decode)   # an assignment, so a failed check stops the step (set -e)
    ce "$CE_CFG" "$p" "$R/raw/ce" ;;
  repair)
    preflight; need_kb
    [ -f "$R/raw/ce/metaqa_e2e_metrics.json" ] || { echo "run '$0 ce_raw' first" >&2; exit 2; }
    if [ -f "$R/repaired/predictions/results.json" ]; then log "already complete: $R/repaired/predictions"
    else
      p=$(need_decode)
      $PY scripts/exp043_repair_predictions.py --predictions "$p" --before-ce "$R/raw/ce" \
        --out "$R/repaired/predictions/results.json"
    fi ;;
  ce_repaired)
    preflight; need_kb
    ce "$CE_CFG" "$R/repaired/predictions/results.json" "$R/repaired/ce" ;;
  ce_repaired_norm)
    preflight; need_kb
    ce "$CE_NORM_CFG" "$R/repaired/predictions/results.json" "$R/repaired_norm/ce" ;;
  ce_exp046)
    # ===================================================================================================
    # PLACEHOLDER - exp-046's frozen compiler fixes. Filled in by the LEAD once exp-046 merges; nothing
    # here implements exp-046. Fill in, in one commit before this step first runs on the fresh set:
    #   1. the exp-046 compile-execute config(s) pointed at the fresh set (as metaqa_compile_execute_fresh250*.json
    #      do for exp-039/045), and the exact predictions exp-046 applies its fixes to (e.g. $R/repaired/predictions);
    #   2. the run dir: $R/exp046/ce (scripts/exp047_report.py reads arm "exp046" from there);
    #   3. configs/exp047_report.json -> fixes[name=exp046]: status "ready", the base arm it is compared with,
    #      and the eval250 reference (exp-046's committed metrics.json + the JSON paths of its two arms).
    # ADR 0053 item 6 fixes the rule that decides its cells' family membership before any decode.
    # ===================================================================================================
    echo "ce_exp046 is a placeholder until exp-046 merges (see experiments/exp-047/run.sh and ADR 0053 item 6)" >&2
    exit 2 ;;
  report)
    preflight
    args=()
    for a in raw repaired repaired_norm exp046 oracle; do
      [ -f "$R/$a/ce/metaqa_e2e_metrics.json" ] && args+=(--arm "$a=$R/$a/ce")
    done
    $PY scripts/exp047_report.py "${args[@]}" --out experiments/exp-047/metrics.json ;;
  cpu_after_gpu) for s in ce_raw repair ce_repaired ce_repaired_norm oracle report; do bash "$0" "$s"; done ;;
  *) echo "usage: $0 {eval_set|smoke|decode|oracle|ce_raw|repair|ce_repaired|ce_repaired_norm|ce_exp046|report|cpu_after_gpu}" >&2; exit 2 ;;
esac
