#!/usr/bin/env python3
"""exp-049 (ADR 0055): the MetaQA few-shot pool in its NTM train wording (pool').

The decomposer's MetaQA few-shot pool (``few_shot/few_shot_decompositions.json``, 89 items: 27 / 31 / 31
per hop) holds MetaQA TRAIN questions (exp-045, ``experiments/exp-045/exemplar_provenance.json``). MetaQA
ships an NTM paraphrase of every train line (``{hop}-hop/ntm/qa_train.txt``, same order as vanilla). This
script builds pool' = the same 89 items, each with the question text of the SAME train line in the NTM
file, and the gold decomposition UNCHANGED:

1. both train files of each hop must match their pinned sha256 and line count (vanilla: the mirror
   revision exp-039 used; NTM: the same pinned third-party commit exp-048 took ``qa_test.txt`` from);
2. alignment is verified on EVERY train line: same line count, the NTM line keeps the vanilla line's
   answer field and its single bracketed topic entity (refused otherwise);
3. each pool item is traced to the vanilla train line(s) of its hop whose question (brackets removed)
   equals the pool question exactly; the stored ``masked`` field must equal that line with its bracketed
   topic replaced by the item's placeholder (``[MOVIE]`` / ``[PERSON]``) - the construction is checked on
   every item before it is reused;
4. pool' item = {question: NTM line, brackets removed, stripped; masked: NTM line with its bracketed topic
   replaced by the SAME placeholder (the retrieval embeddings are computed over this field, as for the
   vanilla pool); decomposition: unchanged}. The entity string of the decomposition (the line's topic)
   must appear in the decomposition and in the NTM question text.

An item that cannot be traced to exactly one NTM wording, or whose entity is missing from its NTM text,
keeps its vanilla item and is counted in ``kept_vanilla`` with the reason (expected 0; recorded, never
silently dropped). The pool' file goes to the data folder (never into git); the committed manifest holds
line indices, question sha256s and counts, no text.

    python scripts/build_metaqa_ntm_pool.py --config metaqa_pool_ntm_train.json \
        --manifest experiments/exp-049/pool_ntm_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_metaqa_eval_set import BRACKET_RX, normalize_text, parse_line  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
PLACEHOLDERS = ("[MOVIE]", "[PERSON]")


def sha256_lf_bytes(b: bytes) -> str:
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_pinned(path: Path, pin: dict) -> list[str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    if digest != pin["sha256"] or len(lines) != int(pin["lines"]):
        raise SystemExit(f"{path}: sha256 {digest} / {len(lines)} lines does not match the pinned "
                         f"{pin['sha256']} / {pin['lines']}")
    return lines


def check_alignment(van: list[str], ntm: list[str]) -> dict:
    """Every line: one bracketed topic in each, same topic, same answer field. Refuses on any difference."""
    if len(van) != len(ntm):
        raise SystemExit(f"NTM train file has {len(ntm)} lines, vanilla {len(van)}: not aligned")
    same_text = 0
    for i, (v, n) in enumerate(zip(van, ntm)):
        vq, va = v.rstrip("\r\n").split("\t")
        nq, na = n.rstrip("\r\n").split("\t")
        if len(BRACKET_RX.findall(vq)) != 1 or len(BRACKET_RX.findall(nq)) != 1:
            raise SystemExit(f"line {i}: expected exactly one bracketed entity per line")
        if va != na:
            raise SystemExit(f"line {i}: NTM answers differ from vanilla")
        if BRACKET_RX.search(vq).group(1) != BRACKET_RX.search(nq).group(1):
            raise SystemExit(f"line {i}: NTM topic entity differs from vanilla")
        same_text += normalize_text(parse_line(v)[0]) == normalize_text(parse_line(n)[0])
    return {"lines": len(van), "answers_equal": len(van), "topic_entity_equal": len(van),
            "one_bracketed_entity_per_line": len(van), "text_equal_normalised": same_text}


def masked_from_line(raw_question: str, placeholder: str) -> str:
    """The pool's ``masked`` construction: the bracketed topic replaced by its placeholder, stripped."""
    m = BRACKET_RX.search(raw_question)
    return (raw_question[:m.start()] + placeholder + raw_question[m.end():]).strip()


def build_pool(pool: dict, van_by_hop: dict, ntm_by_hop: dict) -> tuple[dict, dict]:
    """-> (pool', per-hop manifest records). ``*_by_hop`` = {hop: [raw qa line, ...]}."""
    out_pool: dict = {k: v for k, v in pool.items() if k not in ("1hop", "2hop", "3hop")}
    records: dict = {}
    for h in HOPS:
        van, ntm = van_by_hop[h], ntm_by_hop[h]
        index: dict = {}
        for i, line in enumerate(van):
            index.setdefault(parse_line(line)[0].strip(), []).append(i)
        items_out, rec_items = [], []
        kept_vanilla: dict = {}
        for it in pool[f"{h}hop"]:
            q = it["question"]
            ph = [p for p in PLACEHOLDERS if p in it["masked"]]
            hits = index.get(q.strip(), [])
            ntm_texts = sorted({parse_line(ntm[i])[0].strip() for i in hits})
            reason = None
            if len(ph) != 1 or sum(it["masked"].count(p) for p in PLACEHOLDERS) != 1:
                reason = "stored masked field does not hold exactly one placeholder"
            elif not hits:
                reason = "no vanilla train line of this hop equals the pool question"
            elif len(ntm_texts) != 1:
                reason = f"{len(hits)} matching train lines with {len(ntm_texts)} different NTM wordings"
            else:
                i = hits[0]
                vq_raw = van[i].split("\t")[0]
                topic = BRACKET_RX.search(vq_raw).group(1)
                if masked_from_line(vq_raw, ph[0]) != it["masked"]:
                    reason = "stored masked field is not the line with its topic replaced"
                elif topic not in it["decomposition"]:
                    reason = "topic entity string not in the gold decomposition"
            if reason is None:
                nq_raw = ntm[i].split("\t")[0]
                nq = parse_line(ntm[i])[0].strip()
                if topic not in nq:
                    reason = "topic entity string not in the NTM question"
            if reason is not None:
                kept_vanilla[q] = reason
                items_out.append(dict(it))
                rec_items.append({"kept_vanilla": reason, "vanilla_question_sha256": sha_text(q)})
                continue
            new = dict(it)
            new["question"] = nq
            new["masked"] = masked_from_line(nq_raw, ph[0])
            items_out.append(new)
            rec_items.append({
                "train_line_0based": i, "train_lines_matching": len(hits),
                "vanilla_question_sha256": sha_text(q), "ntm_question_sha256": sha_text(nq),
                "ntm_masked_sha256": sha_text(new["masked"]), "decomposition_sha256": sha_text(it["decomposition"]),
                "placeholder": ph[0],
                "ntm_text_equal_vanilla_normalised": normalize_text(nq) == normalize_text(q),
                "ntm_masked_equal_vanilla_masked_normalised": normalize_text(new["masked"]) == normalize_text(it["masked"]),
            })
        out_pool[f"{h}hop"] = items_out
        n_ok = sum("kept_vanilla" not in r for r in rec_items)
        records[str(h)] = {
            "items": len(rec_items), "ntm_wording": n_ok, "kept_vanilla": len(kept_vanilla),
            "kept_vanilla_reasons": sorted(set(kept_vanilla.values())),
            "ntm_text_equal_vanilla_normalised": sum(bool(r.get("ntm_text_equal_vanilla_normalised")) for r in rec_items),
            "ntm_masked_equal_vanilla_masked_normalised":
                sum(bool(r.get("ntm_masked_equal_vanilla_masked_normalised")) for r in rec_items),
            "decompositions_unchanged": len(rec_items),
            "items_detail": rec_items,
        }
    return out_pool, records


def dump_pool(pool: dict) -> bytes:
    """Deterministic bytes (LF), so the pinned sha256 is the same on every OS."""
    return (json.dumps(pool, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="metaqa_pool_ntm_train.json")
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths["data_root_resolved"])
    pool_path = resolve_path(require(paths, "repo." + require(cfg, "pool_key")), _REPO_ROOT)
    pool_bytes = pool_path.read_bytes()
    if sha256_lf_bytes(pool_bytes) != require(cfg, "pool_sha256_lf"):
        raise SystemExit(f"{pool_path}: sha256 (LF) differs from the pinned {cfg['pool_sha256_lf']}")
    pool = json.loads(pool_bytes.decode("utf-8"))
    van_dir = resolve_path(require(paths, "datasets." + require(cfg, "vanilla_dir_key")), data_root)
    ntm_dir = resolve_path(require(paths, "datasets." + require(cfg, "ntm_dir_key")), data_root)

    van_by_hop, ntm_by_hop, alignment = {}, {}, {}
    for h in HOPS:
        van_by_hop[h] = read_pinned(van_dir / f"{h}-hop" / "vanilla" / "qa_train.txt", require(cfg, f"vanilla_train.{h}"))
        ntm_by_hop[h] = read_pinned(ntm_dir / f"{h}-hop" / "ntm" / "qa_train.txt", require(cfg, f"ntm_train.{h}"))
        alignment[str(h)] = check_alignment(van_by_hop[h], ntm_by_hop[h])
        print(f"hop {h}: train alignment {alignment[str(h)]}")

    new_pool, records = build_pool(pool, van_by_hop, ntm_by_hop)
    blob = dump_pool(new_pool)
    out_path = resolve_path(require(paths, "repo." + require(cfg, "output_pool_key")), _REPO_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    want = cfg.get("output_sha256")
    manifest = {
        "script": Path(__file__).name, "pool_source": require(cfg, "pool_key"),
        "pool_source_sha256_lf": cfg["pool_sha256_lf"], "output_pool_key": cfg["output_pool_key"],
        "output_sha256": digest, "vanilla_train": cfg["vanilla_train"], "ntm_train": cfg["ntm_train"],
        "ntm_source": cfg["ntm_source"], "train_alignment": alignment,
        "totals": {k: sum(records[str(h)][k] for h in HOPS)
                   for k in ("items", "ntm_wording", "kept_vanilla", "ntm_text_equal_vanilla_normalised",
                             "ntm_masked_equal_vanilla_masked_normalised", "decompositions_unchanged")},
        "hops": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["totals"]), f"-> {out_path} (sha256 {digest}); manifest -> {args.manifest}")
    if want and digest != want:
        raise SystemExit(f"pool' sha256 {digest} != pinned output_sha256 {want} in {args.config}")


if __name__ == "__main__":
    main()
