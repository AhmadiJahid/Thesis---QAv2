#!/usr/bin/env bash
# exp-048 (ADR 0054): do the MetaQA pipeline and its frozen post-hoc fixes hold on NEW WORDING? The items are
# exp-039's eval250 items exactly (same 750 lines, same order); the question text is MetaQA's official NTM
# paraphrase of each (configs/metaqa_eval_set_ntm250.json; {hop}-hop/ntm/qa_test.txt is line-aligned with vanilla,
# answers and topic entity unchanged on every line). The decode is exp-039's qwen_prompted, unchanged except the
# question file (configs/decomposer_metaqa_ntm250.json). Every arm pairs item by item with exp-039/043/045/046.
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-048/run.sh <step>
#
# steps (contabo unless marked Colab):
#   eval_set          fetch the 3 vanilla qa_test.txt files (pinned mirror revision) and the 3 NTM qa_test.txt files
#                     (pinned GitHub commit; the builder checks every sha256), build the aligned NTM set, refuse unless
#                     it equals experiments/exp-048/eval_set_manifest.json, then the checks (items = eval250's in order,
#                     750 distinct NTM questions, 0 few-shot pool questions)
#   smoke             (Colab, GPU) 6 questions (2/hop) through exp-039's qwen_prompted decode + strict compile-execute;
#                     exit 3 unless every row is on the similarity few-shot path (not an arm)
#   decode            (Colab, GPU) the 750-question decode (resumable) + gate (settings = exp-039's qwen_prompted
#                     snapshot, experiments/exp-039/run_configs/qwen_prompted.json) + sha256
#   oracle            gold-like decompositions (CPU) -> strict compile-execute (topic + gold = eval250's: a check)
#   ce_raw            strict compile-execute of the raw decode                      (= the exp-039 analogue)
#   repair            exp-043's frozen repair (ADR 0049) of ce_raw's non-executed items
#   ce_repaired       strict compile-execute of the repaired predictions            (= the exp-043 analogue)
#   ce_repaired_norm  the same + exp-045's frozen entity normaliser (ADR 0051)     (= the exp-045 arm B analogue)
#   ce_exp046         (contabo: R needs torch) exp-046's FROZEN T, R, TR (ADR 0052) on the repaired predictions
#                     (= exp-046 A+T / A+R / A+TR), via --kg-eval-config metaqa_kg_eval_{t,r,tr}.json; refuses
#                     unless the T/R files equal exp-046's merge commit (EXP046_FROZEN)
#   vanilla_inputs    copy (never link) the stored eval250 per-item dumps of each stage into $R/vanilla/<arm>/analysis
#                     for the paired NTM-vs-vanilla secondary; the report checks their pinned sha256s and that they
#                     reproduce the committed eval250 EM counts. Sources: VANILLA_EXP046 (an exp-046 runs dir; default
#                     ~/thesis-exp046/Thesis---QAv2/runs/exp-046 on contabo) and VANILLA_EXP045_B (exp-045's B/ce dir;
#                     it lives on the laptop, so copy it to contabo first). Skips arms already present.
#   report            scripts/exp048_report.py -> experiments/exp-048/metrics.json (+ .tables.md)
#   cpu_after_gpu     ce_raw repair ce_repaired ce_repaired_norm ce_exp046 oracle vanilla_inputs report
#                     (after the Colab decode is copied back to runs/exp-048/decode/; on contabo, see below)
#
# A finished compile-execute or decode is never redone; an interrupted decode resumes.
# Exit 3 = a gate failed; exit 4 = not enough FREE VRAM (nothing started). PY defaults to "python".
#
# CPU steps on contabo (ce_exp046's R loads intfloat/e5-small-v2 through torch). The checkout must sit NEXT TO the
# data folder, because configs/paths.json resolves data_root as ../thesis-qav2-data from the repo root:
#   ~/thesis-exp046/thesis-qav2-data     data (metaqa/kb.txt, metaqa/eval250/; the NTM set lands in metaqa/ntm250/)
#   ~/thesis-exp046/exp048               a git worktree of ~/thesis-exp046/Thesis---QAv2 on this branch
#   PY=~/thesis-exp046/.venv/bin/python  Python 3.12, torch 2.10.0+cpu, transformers 5.5.4 (ADR 0052 item 9)
# e.g. (in tmux):  cd ~/thesis-exp046/exp048 && PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-048/run.sh cpu_after_gpu
set -euo pipefail
PY=${PY:-python}
R=runs/exp-048
DATA=${DATA_ROOT:-../thesis-qav2-data}
MIRROR=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
NTM_RAW=https://raw.githubusercontent.com/000Justin000/agnav/193d31cc33a4e2b99d9980cd122fec52ffc27213/datasets/MetaQA
KB_SHA=9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af
DECODE_CFG=decomposer_metaqa_ntm250.json
CE_CFG=metaqa_compile_execute_ntm250.json
CE_NORM_CFG=metaqa_compile_execute_ntm250_entnorm.json
VRAM_GIB=10   # as exp-045: Qwen3.5-9B 4-bit + e5-small; exp-039 sampled 12.8 GiB whole-GPU peak on an L4
# exp-046 (ADR 0052) as merged to main (PR #87): T and R, their kg-eval configs and the code that applies them
# must equal this commit when ce_exp046 runs (relation_head.json's sha256 b0c301d2... is also checked by the loader)
EXP046_FROZEN=7f9841a817a8657caed019d2f975f74bc2de4c3e
EXP046_FILES=(configs/metaqa_kg_eval.json configs/metaqa_kg_eval_t.json configs/metaqa_kg_eval_r.json
  configs/metaqa_kg_eval_tr.json configs/metaqa_step_templates_exp046.json configs/metaqa_relation_classifier_exp046.json
  experiments/exp-046/relation_head.json scripts/metaqa_step_fallback.py scripts/evaluate_decompositions.py
  scripts/run_metaqa_compile_execute.py)

log() { echo "[exp-048 $(date -Iseconds)] $*"; }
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
need_ntm_set() {
  for h in 1 2 3; do
    [ -f "$DATA/metaqa/ntm250/refined_${h}hop.txt" ] || { echo "NTM set missing: run '$0 eval_set' first" >&2; exit 2; }
  done
  # the files must be the committed build: eval250's items in order, 750 distinct, 0 few-shot pool questions
  mkdir -p "$R"
  $PY scripts/exp048_overlap_check.py --out "$R/overlap_checks.json" > /dev/null
  log "NTM set = committed manifest (eval250's items in order); 0 overlap with the few-shot pool"
}

ce() {  # $1 config, $2 predictions, $3 run dir, [$4 kg-eval config replacing the one $1 names (exp-046)]
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config "$1" --predictions "$2" --run-dir "$3" --seed 42 \
    ${4:+--kg-eval-config "$4"}
}
exp046_frozen() {  # exp-046's T/R as merged; refuses on any difference (exit 3) or if the commit is unknown (exit 2)
  git cat-file -e "${EXP046_FROZEN}^{commit}" 2>/dev/null \
    || { echo "exp-046 merge commit $EXP046_FROZEN not in this clone (git fetch origin)" >&2; exit 2; }
  if ! git diff --quiet "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}"; then
    echo "refusing ce_exp046: exp-046's frozen T/R files differ from $EXP046_FROZEN:" >&2
    git diff --stat "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}" >&2; exit 3
  fi
  log "exp-046 T/R files = $EXP046_FROZEN"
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
    qs += [ln.strip() for ln in open(f"{data}/metaqa/ntm250/refined_{h}hop.txt", encoding="utf-8") if ln.strip()]
per_hop = Counter(r["hop_count"] for r in rows)
empty = sum(1 for r in rows if not (r.get("decomposition") or "").strip())
checks = {
    "rows_750": len(rows) == 750 and dict(per_hop) == {1: 250, 2: 250, 3: 250},
    "questions_are_ntm_set": sorted(r["question"] for r in rows) == sorted(qs),
    "ntm_questions_key": cfg["questions_template_key"] == "metaqa_ntm250_questions_template",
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
      f="$DATA/metaqa/ntm_mirror/${h}-hop/ntm/qa_test.txt"
      if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; curl -sSfL -o "$f" "$NTM_RAW/${h}-hop/ntm/qa_test.txt"; fi
    done
    mkdir -p "$R"
    $PY scripts/build_metaqa_eval_set.py --config metaqa_eval_set_ntm250.json --manifest "$R/eval_set_manifest.json"
    $PY - "$R/eval_set_manifest.json" experiments/exp-048/eval_set_manifest.json <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for d in (a, b):
    d.pop("created_utc", None)
if a != b:
    sys.exit("built NTM set differs from the committed experiments/exp-048/eval_set_manifest.json")
print("NTM set identical to the committed manifest")
PYEOF
    need_ntm_set ;;
  smoke)
    preflight; need_kb; need_ntm_set; launch_clean; vram_gate smoke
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
    preflight; need_kb; need_ntm_set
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
      launch_clean; vram_gate decode; log "decode (exp-039 qwen_prompted settings, NTM set)"
      $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "$DECODE_CFG" \
        --seed 42 --quantization 4bit --output-root "$R/decode/decomposer"
    fi
    d=$(decode_dir)
    decode_gate "$d" "$DATA"
    s=$(sha "$d/results.json"); echo "$s  $d/results.json" > "$R/decode/results.sha256"
    log "decode results.json sha256 $s" ;;
  oracle)
    preflight; need_kb; need_ntm_set
    [ -f "$R/oracle/gold_path/gold_like_decompositions_natural.json" ] || \
      $PY scripts/metaqa_gold_path_check.py --config metaqa_gold_path_check_ntm250.json --run-dir "$R/oracle/gold_path"
    ce "$CE_CFG" "$R/oracle/gold_path/gold_like_decompositions_natural.json" "$R/oracle/ce" ;;
  ce_raw)
    preflight; need_kb; need_ntm_set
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
    # exp-046's frozen T, R, TR (ADR 0052 items 3, 10) applied unchanged to the NTM analogue of exp-046's
    # input A (= exp-043 after repair = $R/repaired), strict compile-execute on the NTM set: the eval-set config
    # stays $CE_CFG and only the kg-eval config is swapped, exactly as exp-046's run.sh does on eval250.
    # Each arm is compared with $R/repaired/ce (configs/exp048_report.json fixes exp046_T / exp046_R / exp046_TR).
    preflight; need_kb; exp046_frozen
    [ -f "$R/repaired/ce/metaqa_e2e_metrics.json" ] || { echo "run '$0 ce_repaired' first" >&2; exit 2; }
    for f in t r tr; do
      ce "$CE_CFG" "$R/repaired/predictions/results.json" "$R/exp046_$f/ce" "metaqa_kg_eval_$f.json"
    done ;;
  vanilla_inputs)
    # the stored eval250 per-item dumps of each stage, for the paired NTM-vs-vanilla secondary (ADR 0054 item 7a);
    # exp048_report.py refuses unless they hash to configs/exp048_report.json's pins and reproduce the committed counts
    V46=${VANILLA_EXP046:-$HOME/thesis-exp046/Thesis---QAv2/runs/exp-046}
    V45B=${VANILLA_EXP045_B:-}
    for a in raw repaired repaired_norm exp046_t exp046_r exp046_tr oracle; do
      dst="$R/vanilla/$a/analysis"
      if [ -f "$dst/success.json" ] && [ -f "$dst/compile_fail.json" ] && [ -f "$dst/exec_fail.json" ]; then
        log "already present: $dst"; continue
      fi
      case $a in
        raw) src="$V46/inputs/stored/exp039_qwen_prompted_ce/analysis" ;;
        repaired) src="$V46/inputs/stored/A_ce/analysis" ;;
        repaired_norm) src="${V45B:+$V45B/analysis}" ;;
        exp046_t) src="$V46/arms/A+T/analysis" ;;
        exp046_r) src="$V46/arms/A+R/analysis" ;;
        exp046_tr) src="$V46/arms/A+TR/analysis" ;;
        oracle) src="$V46/inputs/stored/oracle_ce/analysis" ;;
      esac
      if [ -n "$src" ] && [ -f "$src/success.json" ]; then
        mkdir -p "$dst"; cp "$src/success.json" "$src/compile_fail.json" "$src/exec_fail.json" "$dst/"
        log "copied $src -> $dst"
      else
        log "NOT available: vanilla $a (source ${src:-unset}); the report leaves it out of the secondary"
      fi
    done ;;
  report)
    preflight
    args=()
    for a in raw repaired repaired_norm exp046_t exp046_r exp046_tr oracle; do
      [ -f "$R/$a/ce/metaqa_e2e_metrics.json" ] && args+=(--arm "$a=$R/$a/ce")
      [ -f "$R/vanilla/$a/analysis/success.json" ] && args+=(--vanilla-arm "$a=$R/vanilla/$a/analysis")
    done
    $PY scripts/exp048_report.py "${args[@]}" --out experiments/exp-048/metrics.json ;;
  cpu_after_gpu) for s in ce_raw repair ce_repaired ce_repaired_norm ce_exp046 oracle vanilla_inputs report; do bash "$0" "$s"; done ;;
  *) echo "usage: $0 {eval_set|smoke|decode|oracle|ce_raw|repair|ce_repaired|ce_repaired_norm|ce_exp046|vanilla_inputs|report|cpu_after_gpu}" >&2; exit 2 ;;
esac
