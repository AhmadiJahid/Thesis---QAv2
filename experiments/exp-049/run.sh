#!/usr/bin/env bash
# exp-049 (ADR 0055): does a train-only, paraphrase-aware few-shot pool close part of the paraphrase gap?
# pool' = the decomposer's 89 MetaQA few-shot items (MetaQA TRAIN questions) with each question replaced by the NTM
# wording of the same train line ({hop}-hop/ntm/qa_train.txt, line-aligned with vanilla, verified on every line) and
# the gold decompositions unchanged (scripts/build_metaqa_ntm_pool.py; sha256-pinned in configs/metaqa_pool_ntm_train.json).
# Two decodes, each = exp-039's qwen_prompted with ONE change, the few-shot pool:
#   ntm  the exp-048 NTM set (configs/decomposer_metaqa_ntm250_poolntm.json = exp-048's decode config + pool')
#   van  vanilla eval250        (configs/decomposer_metaqa_eval250_poolntm.json = exp-039's decode config + pool')
# Run from the repo root of a CLEAN checkout with the data folder next to the clone (docs/compute.md).
#
#   bash experiments/exp-049/run.sh <step>
#
# steps (contabo unless marked Colab):
#   eval_set          fetch the pinned vanilla / NTM qa_test.txt and qa_train.txt files; rebuild eval250 (refused unless
#                     = exp-039's manifest), the NTM set (refused unless = exp-048's manifest) and pool' (refused unless
#                     its sha256 = the pin and its manifest = experiments/exp-049/pool_ntm_manifest.json); then the
#                     overlap check (0 pool / pool' questions among the 750 NTM questions and their 750 eval250 forms)
#   retrieval_preview (Colab, needs sentence-transformers) the decoder's few-shot selection replayed with both pools
#                     (descriptive; -> runs/exp-049/retrieval_preview.json)
#   smoke             (Colab, GPU) 6 NTM questions (2/hop) decoded with pool' + strict compile-execute; exit 3 unless
#                     every row is on the similarity few-shot path (not an arm)
#   decode_ntm        (Colab, GPU) the 750-question NTM decode with pool' (resumable) + gate + sha256
#   decode_van        (Colab, GPU) the 750-question eval250 decode with pool' (resumable) + gate + sha256
#   ce_raw_<s>        strict compile-execute of decode <s> (s = ntm | van)
#   repair_<s>        exp-043's frozen repair (ADR 0049) of ce_raw_<s>'s non-executed items
#   ce_repaired_<s>   strict compile-execute of the repaired predictions
#   ce_r_<s>          (torch: contabo venv) exp-046's FROZEN R (ADR 0052) on the repaired predictions, via
#                     --kg-eval-config metaqa_kg_eval_r.json; refuses unless the T/R files equal exp-046's merge commit
#   baseline_inputs   copy (never link) the stored per-item dumps the arms are paired with into $R/baseline/<name>/analysis:
#                     exp-048's NTM raw / repaired / exp046_r (EXP048_RUNS, default ~/thesis-exp046/exp048/runs/exp-048)
#                     and exp-048's copies of exp-039 raw / exp-043 repaired / exp-046 A+R on eval250 ($EXP048_RUNS/vanilla)
#   report            scripts/exp049_report.py -> experiments/exp-049/metrics.json (+ .tables.md); with the Colab
#                     retrieval preview (runs/exp-049/colab/retrieval_preview.json) if copied back
#   cpu_after_gpu     eval_set, then for s in ntm van: ce_raw repair ce_repaired ce_r; baseline_inputs report
#                     (after the Colab decodes are copied back to runs/exp-049/{ntm,van}/decode/; on contabo, see below)
#
# A finished compile-execute or decode is never redone; an interrupted decode resumes.
# Exit 3 = a gate failed; exit 4 = not enough FREE VRAM (nothing started). PY defaults to "python".
#
# CPU steps on contabo (ce_r loads intfloat/e5-small-v2 through torch). The checkout must sit NEXT TO the data folder:
#   ~/thesis-exp046/thesis-qav2-data     data
#   ~/thesis-exp046/exp049               a git worktree of ~/thesis-exp046/Thesis---QAv2 on this branch
#   PY=~/thesis-exp046/.venv/bin/python  Python 3.12, torch 2.10.0+cpu, transformers 5.5.4 (ADR 0052 item 9)
# e.g. (in tmux):  cd ~/thesis-exp046/exp049 && PY=~/thesis-exp046/.venv/bin/python bash experiments/exp-049/run.sh cpu_after_gpu
set -euo pipefail
PY=${PY:-python}
R=runs/exp-049
DATA=${DATA_ROOT:-../thesis-qav2-data}
MIRROR=https://huggingface.co/datasets/camazlucas/MetaQA/resolve/f83854092893610686ab19f2038c039afa9bc643
NTM_RAW=https://raw.githubusercontent.com/000Justin000/agnav/193d31cc33a4e2b99d9980cd122fec52ffc27213/datasets/MetaQA
KB_SHA=9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af
VRAM_GIB=10   # as exp-045/047/048: Qwen3.5-9B 4-bit + e5-small
declare -A DECODE_CFG=([ntm]=decomposer_metaqa_ntm250_poolntm.json [van]=decomposer_metaqa_eval250_poolntm.json)
declare -A CE_CFG=([ntm]=metaqa_compile_execute_ntm250.json [van]=metaqa_compile_execute_eval250.json)
declare -A Q_KEY=([ntm]=metaqa_ntm250_questions_template [van]=metaqa_eval250_questions_template)
declare -A Q_DIR=([ntm]=ntm250 [van]=eval250)
# exp-048's decode commit (PR #88): the decoder, its prompts, the masker, the vanilla pool, the two vanilla-pool decode
# configs and the requirements must be byte-identical to it, so the only difference from exp-048 / exp-039 is the pool
EXP048_DECODE_COMMIT=185eb0de176428654f6d5d0f55fd66aeddae1f24
DECODER_FILES=(components/decomposer src configs/masking.json configs/model_limits.json requirements.txt
  few_shot/few_shot_decompositions.json configs/decomposer_metaqa_ntm250.json configs/decomposer_metaqa_eval250.json)
# exp-046 (ADR 0052) as merged to main (PR #87), as in exp-048's run.sh
EXP046_FROZEN=7f9841a817a8657caed019d2f975f74bc2de4c3e
EXP046_FILES=(configs/metaqa_kg_eval.json configs/metaqa_kg_eval_r.json configs/metaqa_relation_classifier_exp046.json
  experiments/exp-046/relation_head.json scripts/metaqa_step_fallback.py scripts/evaluate_decompositions.py
  scripts/run_metaqa_compile_execute.py)

log() { echo "[exp-049 $(date -Iseconds)] $*"; }
sha() { $PY -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }
set_ok() { case "${1:-}" in ntm|van) ;; *) echo "set must be ntm or van, got '${1:-}'" >&2; exit 2 ;; esac; }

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
need_inputs() {  # pool' = the pinned build, both sets = the committed builds, 0 overlap (exit non-zero otherwise)
  mkdir -p "$R"
  $PY scripts/exp049_overlap_check.py --out "$R/overlap_checks.json" > /dev/null
  log "pool' = pinned build; NTM set and eval250 = committed manifests; 0 pool/pool' questions among the 1,500"
}
decoder_frozen() {  # exit 3 unless the decode path equals exp-048's decode commit
  git cat-file -e "${EXP048_DECODE_COMMIT}^{commit}" 2>/dev/null \
    || { echo "exp-048 decode commit $EXP048_DECODE_COMMIT not in this clone (git fetch origin)" >&2; exit 2; }
  if ! git diff --quiet "$EXP048_DECODE_COMMIT" HEAD -- "${DECODER_FILES[@]}"; then
    echo "refusing: the decode path differs from exp-048's decode commit $EXP048_DECODE_COMMIT:" >&2
    git diff --stat "$EXP048_DECODE_COMMIT" HEAD -- "${DECODER_FILES[@]}" >&2; exit 3
  fi
  log "decode path = exp-048's decode commit $EXP048_DECODE_COMMIT (the pool is the only difference)"
}
exp046_frozen() {
  git cat-file -e "${EXP046_FROZEN}^{commit}" 2>/dev/null \
    || { echo "exp-046 merge commit $EXP046_FROZEN not in this clone (git fetch origin)" >&2; exit 2; }
  if ! git diff --quiet "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}"; then
    echo "refusing ce_r: exp-046's frozen R files differ from $EXP046_FROZEN:" >&2
    git diff --stat "$EXP046_FROZEN" HEAD -- "${EXP046_FILES[@]}" >&2; exit 3
  fi
  log "exp-046 R files = $EXP046_FROZEN"
}
ce() {  # $1 config, $2 predictions, $3 run dir, [$4 kg-eval config replacing the one $1 names (exp-046)]
  if [ -f "$3/metaqa_e2e_metrics.json" ]; then log "already complete: $3"; return 0; fi
  $PY scripts/run_metaqa_compile_execute.py --config "$1" --predictions "$2" --run-dir "$3" --seed 42 \
    ${4:+--kg-eval-config "$4"}
}
decode_dir() {  # $1 set -> the one decode dir
  local dirs n
  dirs=$(find "$R/$1/decode/decomposer" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort)
  n=$(printf '%s' "$dirs" | grep -c . || true)
  [ "$n" -le 1 ] || { echo "$R/$1/decode/decomposer holds $n run dirs; keep exactly one" >&2; exit 2; }
  printf '%s' "$dirs"
}
need_decode() {  # $1 set -> the finished decode's results.json, checked against the sha256 written at decode time
  local d; d=$(decode_dir "$1")
  [ -n "$d" ] && [ -f "$d/results.json" ] || { echo "no finished decode under $R/$1/decode/decomposer" >&2; exit 2; }
  [ -f "$R/$1/decode/results.sha256" ] && [ "$(sha "$d/results.json")" = "$(cut -d' ' -f1 "$R/$1/decode/results.sha256")" ] \
    || { echo "$d/results.json does not match $R/$1/decode/results.sha256 (copied back intact?)" >&2; exit 2; }
  printf '%s' "$d/results.json"
}

decode_gate() {  # $1 run dir, $2 set, $3 data root: settings = exp-039 qwen_prompted's snapshot, pool = pool'
  $PY - "$1" "$(git rev-parse HEAD)" experiments/exp-039/run_configs/qwen_prompted.json "$3" "$2" \
      "${DECODE_CFG[$2]}" "${Q_KEY[$2]}" "${Q_DIR[$2]}" <<'PYEOF'
import hashlib, json, sys
from collections import Counter
from pathlib import Path
d, commit, ref_path, data, set_name, want_cfg, want_qkey, qdir = sys.argv[1:9]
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
# the pool: the shared config this run read names pool', and pool' on disk is the pinned build
shared = json.load(open(Path("configs") / want_cfg, encoding="utf-8"))
paths = json.load(open("configs/paths.json", encoding="utf-8"))
pin = json.load(open("configs/metaqa_pool_ntm_train.json", encoding="utf-8"))
pool_file = Path(paths["repo"][shared["few_shot_pool_key"]])
pool_sha = hashlib.sha256(pool_file.read_bytes()).hexdigest() if pool_file.exists() else None
qs = []
for h in (1, 2, 3):
    qs += [ln.strip() for ln in open(f"{data}/metaqa/{qdir}/refined_{h}hop.txt", encoding="utf-8") if ln.strip()]
per_hop = Counter(r["hop_count"] for r in rows)
empty = sum(1 for r in rows if not (r.get("decomposition") or "").strip())
checks = {
    "rows_750": len(rows) == 750 and dict(per_hop) == {1: 250, 2: 250, 3: 250},
    "questions_are_the_set": sorted(r["question"] for r in rows) == sorted(qs),
    "questions_key": cfg["questions_template_key"] == want_qkey,
    "shared_config_is_the_pool_prime_config": Path(cfg["shared_config"]).name == want_cfg,
    "pool_key_is_pool_prime": shared["few_shot_pool_key"] == pin["output_pool_key"],
    "pool_prime_sha256_pinned": pool_sha == pin["output_sha256"],
    "settings_equal_exp039_qwen_prompted": not diff,
    "no_prompt_variant": "prompt_variant" not in cfg,
    "commit": cfg["git"]["commit"] == commit, "clean_tree": cfg["git"].get("dirty") is False,
    "unguided": cfg["guided"] is False and all(r["prompt_hop_count"] is None for r in rows),
    "similarity_few_shot": all(r["few_shot_source"] == "similarity" for r in rows),
    "ceiling_asserted": bool(met["model_size"]["ceiling_asserted"]), "not_dry_run": met.get("dry_run") is False,
    "not_all_empty": empty < len(rows),
}
out = {"ok": all(checks.values()), "set": set_name, "checks": checks,
       "settings_diff_vs_exp039": {k: list(v) for k, v in diff.items()}, "pool_prime_sha256": pool_sha,
       "rows_empty": empty, "rows_at_max_new_tokens": sum(1 for r in rows if r.get("hit_max_new_tokens")),
       "prompt_tokens_mean": sum(r.get("prompt_tokens") or 0 for r in rows) / max(len(rows), 1),
       "step_lines_per_hop": {h: dict(Counter(r["step_lines"] for r in rows if r["hop_count"] == h)) for h in (1, 2, 3)}}
json.dump(out, open(f"{d}/../../decode_gate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["ok"] else 3)
PYEOF
}

decode() {  # $1 set
  preflight; need_kb; need_inputs; decoder_frozen
  local d
  mkdir -p "$R/$1/decode/decomposer"
  d=$(decode_dir "$1")
  if [ -n "$d" ] && [ -f "$d/results.json" ]; then
    log "decode $1 already complete: $d"
  elif [ -n "$d" ] && [ -f "$d/resume_key.json" ]; then
    launch_clean; vram_gate "decode_$1"; log "resuming $d"
    $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "${DECODE_CFG[$1]}" \
      --seed 42 --quantization 4bit --resume "$d"
  elif [ -n "$d" ]; then
    echo "$d is neither complete nor resumable" >&2; exit 2
  else
    launch_clean; vram_gate "decode_$1"; log "decode $1 (exp-039 qwen_prompted settings, pool')"
    $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "${DECODE_CFG[$1]}" \
      --seed 42 --quantization 4bit --output-root "$R/$1/decode/decomposer"
  fi
  d=$(decode_dir "$1")
  decode_gate "$d" "$1" "$DATA"
  s=$(sha "$d/results.json"); echo "$s  $d/results.json" > "$R/$1/decode/results.sha256"
  log "decode $1 results.json sha256 $s"
}

fetch() {  # $1 url, $2 dest
  if [ ! -f "$2" ]; then mkdir -p "$(dirname "$2")"; curl -sSfL -o "$2.part" "$1"; mv "$2.part" "$2"; fi
}

step="${1:-}"
case "$step" in
  eval_set)
    preflight
    for h in 1 2 3; do
      for split in test train; do
        fetch "$MIRROR/${h}-hop/vanilla/qa_${split}.txt" "$DATA/metaqa/vanilla_mirror/${h}-hop/vanilla/qa_${split}.txt"
        fetch "$NTM_RAW/${h}-hop/ntm/qa_${split}.txt" "$DATA/metaqa/ntm_mirror/${h}-hop/ntm/qa_${split}.txt"
      done
    done
    mkdir -p "$R/build"
    $PY scripts/build_metaqa_eval_set.py --manifest "$R/build/eval250_manifest.json"
    $PY scripts/build_metaqa_eval_set.py --config metaqa_eval_set_ntm250.json --manifest "$R/build/ntm250_manifest.json"
    $PY scripts/build_metaqa_ntm_pool.py --config metaqa_pool_ntm_train.json --manifest "$R/build/pool_ntm_manifest.json"
    $PY - "$R/build" <<'PYEOF'
import json, sys
b = sys.argv[1]
for built, ref in (("eval250_manifest.json", "experiments/exp-039/eval_set_manifest.json"),
                   ("ntm250_manifest.json", "experiments/exp-048/eval_set_manifest.json"),
                   ("pool_ntm_manifest.json", "experiments/exp-049/pool_ntm_manifest.json")):
    a, c = json.load(open(f"{b}/{built}")), json.load(open(ref))
    for d in (a, c):
        d.pop("created_utc", None)
    if a != c:
        sys.exit(f"built {built} differs from the committed {ref}")
    print(f"{built} identical to the committed {ref}")
PYEOF
    need_inputs ;;
  retrieval_preview)
    preflight; need_kb; need_inputs
    $PY scripts/exp049_retrieval_preview.py --out "$R/retrieval_preview.json" ;;
  smoke)
    preflight; need_kb; need_inputs; decoder_frozen; launch_clean; vram_gate smoke
    rm -rf "$R/smoke"
    $PY components/decomposer/run_decomposer.py --model qwen3_5_9b --config "${DECODE_CFG[ntm]}" \
      --seed 42 --quantization 4bit --sample-size 2 --output-root "$R/smoke/decomposer"
    $PY scripts/run_metaqa_compile_execute.py --config "${CE_CFG[ntm]}" \
      --predictions "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" --run-dir "$R/smoke/ce" \
      --seed 42 --allow-unpinned-eval-set
    $PY - "$(ls "$R"/smoke/decomposer/*/results.json | head -n 1)" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
assert len(rows) == 6, len(rows)
for r in rows:
    print(r["hop_count"], r.get("few_shot_source"), "|", r["question"], "=>", (r["decomposition"] or "").replace("\n", " // "))
bad = [(r["question"], r.get("few_shot_source")) for r in rows if r.get("few_shot_source") != "similarity"]
if bad:
    print(f"smoke gate: {len(bad)}/6 rows not on the similarity few-shot path: {bad}", file=sys.stderr)
    sys.exit(3)
assert any((r["decomposition"] or "").strip() for r in rows), "every smoke row is empty"
PYEOF
    ;;
  decode_ntm) decode ntm ;;
  decode_van) decode van ;;
  ce_raw_ntm|ce_raw_van)
    s=${step##*_}; set_ok "$s"; preflight; need_kb
    p=$(need_decode "$s")   # an assignment, so a failed check stops the step (set -e)
    ce "${CE_CFG[$s]}" "$p" "$R/$s/raw/ce" ;;
  repair_ntm|repair_van)
    s=${step##*_}; set_ok "$s"; preflight; need_kb
    [ -f "$R/$s/raw/ce/metaqa_e2e_metrics.json" ] || { echo "run '$0 ce_raw_$s' first" >&2; exit 2; }
    if [ -f "$R/$s/repaired/predictions/results.json" ]; then log "already complete: $R/$s/repaired/predictions"
    else
      p=$(need_decode "$s")
      $PY scripts/exp043_repair_predictions.py --predictions "$p" --before-ce "$R/$s/raw/ce" \
        --out "$R/$s/repaired/predictions/results.json"
    fi ;;
  ce_repaired_ntm|ce_repaired_van)
    s=${step##*_}; set_ok "$s"; preflight; need_kb
    ce "${CE_CFG[$s]}" "$R/$s/repaired/predictions/results.json" "$R/$s/repaired/ce" ;;
  ce_r_ntm|ce_r_van)
    s=${step##*_}; set_ok "$s"; preflight; need_kb; exp046_frozen
    [ -f "$R/$s/repaired/ce/metaqa_e2e_metrics.json" ] || { echo "run '$0 ce_repaired_$s' first" >&2; exit 2; }
    ce "${CE_CFG[$s]}" "$R/$s/repaired/predictions/results.json" "$R/$s/exp046_r/ce" metaqa_kg_eval_r.json ;;
  baseline_inputs)
    E48=${EXP048_RUNS:-$HOME/thesis-exp046/exp048/runs/exp-048}
    for st in raw repaired exp046_r; do
      for pair in "ntm_$st=$E48/$st/ce/analysis" "van_$st=$E48/vanilla/$st/analysis"; do
        name=${pair%%=*}; src=${pair#*=}; dst="$R/baseline/$name/analysis"
        if [ -f "$dst/success.json" ] && [ -f "$dst/compile_fail.json" ] && [ -f "$dst/exec_fail.json" ]; then
          log "already present: $dst"; continue
        fi
        if [ -f "$src/success.json" ]; then
          mkdir -p "$dst"; cp "$src/success.json" "$src/compile_fail.json" "$src/exec_fail.json" "$dst/"
          log "copied $src -> $dst"
        else
          log "NOT available: baseline $name ($src); the report marks it missing"
        fi
      done
    done ;;
  report)
    preflight
    args=()
    for s in ntm van; do
      for st in raw repaired exp046_r; do
        [ -f "$R/$s/$st/ce/metaqa_e2e_metrics.json" ] && args+=(--arm "${s}_$st=$R/$s/$st/ce")
        [ -f "$R/baseline/${s}_$st/analysis/success.json" ] && args+=(--baseline "${s}_$st=$R/baseline/${s}_$st/analysis")
      done
    done
    rp=$R/colab/retrieval_preview.json; [ -f "$rp" ] || rp=$R/retrieval_preview.json
    [ -f "$rp" ] && args+=(--retrieval-preview "$rp")
    $PY scripts/exp049_report.py "${args[@]}" --out experiments/exp-049/metrics.json ;;
  cpu_after_gpu)
    bash "$0" eval_set
    for s in ntm van; do
      if [ -d "$R/$s/decode/decomposer" ]; then
        for t in ce_raw repair ce_repaired ce_r; do bash "$0" "${t}_$s"; done
      else
        log "no $s decode copied back: skipping its CPU steps"
      fi
    done
    bash "$0" baseline_inputs; bash "$0" report ;;
  *) echo "usage: $0 {eval_set|retrieval_preview|smoke|decode_ntm|decode_van|ce_raw_<s>|repair_<s>|ce_repaired_<s>|ce_r_<s>|baseline_inputs|report|cpu_after_gpu} (s = ntm|van)" >&2; exit 2 ;;
esac
