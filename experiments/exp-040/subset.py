#!/usr/bin/env python3
"""exp-040: the fixed 50-per-hop evaluation subset of the ADR 0007 pinned 600 (CPU, stdlib only).

Jahid, 2026-12-09: exp-040 runs on 50 questions per hop (150) instead of the pinned 600, to save
GPU time (ADR 0046 amendment). Every arm reads the SAME 150 ids, fixed here before any run:

    draw      python experiments/exp-040/subset.py draw --pinned <exp-014 artifact> \
                  --out experiments/exp-040/subset_50perhop.json
              For each hop 2/3/4: sort that hop's pinned ids, then random.Random(42).sample(.., 50)
              (a fresh generator per hop, so each hop's draw does not depend on the others).
              Written once and committed; the manifest records the ids and their sha256.
    filter    python experiments/exp-040/subset.py filter --manifest experiments/exp-040/subset_50perhop.json \
                  --input <retrieval JSONL over the pinned 600> --out <subset JSONL>
              Keeps the input lines whose query_id is in the manifest, byte for byte and in the
              input's order, and refuses unless exactly the manifest's ids come out (50/50/50).
              An existing --out is never rewritten: it must equal what the filter would write
              (so a resumed decode reads the same bytes, hence the same retrieval sha256).

run_decomposer.py --sample-size is NOT used for this: with --retrieval-input it keeps the first N
rows, which in the hop-ordered artifacts are all 2-hop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HOPS = ("2", "3", "4")
PER_HOP = 50
SEED = 42


_HOP_RX = re.compile(r"^(\d+)hop")


def hop_of(query_id: str) -> str:
    """'2hop__..' -> '2', '3hop1__..' -> '3' (MuSiQue writes the depth before 'hop')."""
    m = _HOP_RX.match(str(query_id))
    return m.group(1) if m else ""


def ids_sha256(ids) -> str:
    """sha256 of the sorted ids, one per line, newline-terminated (UTF-8)."""
    return hashlib.sha256("".join(f"{q}\n" for q in sorted(ids)).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def draw(pinned_ids, per_hop: int = PER_HOP, seed: int = SEED) -> dict[str, list[str]]:
    """Stratified draw: per hop, random.Random(seed).sample(sorted(hop ids), per_hop), sorted."""
    pinned = sorted(set(map(str, pinned_ids)))
    out = {}
    for h in HOPS:
        pool = [q for q in pinned if hop_of(q) == h]
        if len(pool) < per_hop:
            raise SystemExit(f"hop {h}: {len(pool)} pinned ids, cannot draw {per_hop}")
        out[h] = sorted(random.Random(seed).sample(pool, per_hop))
    return out


def manifest(pinned_ids, *, source: str, source_sha256: str, per_hop: int = PER_HOP, seed: int = SEED) -> dict:
    by_hop = draw(pinned_ids, per_hop, seed)
    ids = sorted(q for v in by_hop.values() for q in v)
    return {
        "_note": "exp-040 evaluation subset (ADR 0046 amendment, Jahid 2026-12-09): 50 ids per hop drawn from "
                 "the ADR 0007 pinned 600, used by EVERY exp-040 arm and by the stored exp-020 hardware control. "
                 "Written by experiments/exp-040/subset.py draw before any exp-040 run; never edited.",
        "seed": seed,
        "per_hop": per_hop,
        "method": "per hop h in 2/3/4: random.Random(seed).sample(sorted(pinned ids with prefix '<h>hop'), per_hop), "
                  "fresh generator per hop; ids sorted",
        "drawn_from": {"path_under_runs": source, "sha256": source_sha256,
                       "ids": len(set(map(str, pinned_ids))),
                       "why": "exp-020's retrieval input; run_decomposer asserts its ids are the ADR 0007 pinned 600"},
        "n": len(ids),
        "per_hop_counts": {h: len(v) for h, v in by_hop.items()},
        "ids_sha256": ids_sha256(ids),
        "ids_sha256_rule": "sha256 of the sorted ids, one per line, each newline-terminated, UTF-8",
        "ids_by_hop": by_hop,
    }


def load_manifest(path: Path) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    ids = [q for h in HOPS for q in m["ids_by_hop"][h]]
    if ids_sha256(ids) != m["ids_sha256"] or len(set(ids)) != m["n"]:
        raise SystemExit(f"refusing: {path} ids do not match its recorded ids_sha256 / n")
    if any(len(m["ids_by_hop"][h]) != m["per_hop"] for h in HOPS):
        raise SystemExit(f"refusing: {path} is not {m['per_hop']} ids per hop")
    return m


def manifest_ids(path: Path) -> set[str]:
    m = load_manifest(path)
    return {q for h in HOPS for q in m["ids_by_hop"][h]}


def filter_lines(lines: list[bytes], want: set[str]) -> list[bytes]:
    """The input lines whose query_id is in ``want``, unchanged and in input order; refuses
    unless every wanted id comes out exactly once."""
    kept, seen = [], []
    for line in lines:
        if not line.strip():
            continue
        qid = str(json.loads(line).get("query_id"))
        if qid in want:
            kept.append(line if line.endswith(b"\n") else line + b"\n")
            seen.append(qid)
    if len(seen) != len(set(seen)):
        raise SystemExit("refusing: a subset id occurs more than once in the input")
    missing = want - set(seen)
    if missing:
        raise SystemExit(f"refusing: {len(missing)} subset ids are not in the input, e.g. {sorted(missing)[:5]}")
    return kept


def filter_file(manifest_path: Path, inp: Path, out: Path) -> dict:
    want = manifest_ids(manifest_path)
    kept = filter_lines(inp.read_bytes().splitlines(keepends=True), want)
    data = b"".join(kept)
    got = [str(json.loads(line)["query_id"]) for line in kept]
    per_hop = {h: sum(1 for q in got if hop_of(q) == h) for h in HOPS}
    if set(got) != want or len(got) != len(want):
        raise SystemExit("refusing: the filtered ids are not exactly the manifest's")
    if out.exists():
        if out.read_bytes() != data:
            raise SystemExit(f"refusing: {out} exists and differs from the filter of {inp}; it is a different input")
        action = "verified"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(out)
        action = "written"
    return {"input": str(inp), "input_sha256": file_sha256(inp), "out": str(out), "out_sha256": file_sha256(out),
            "rows": len(kept), "per_hop": per_hop, "action": action}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--pinned", type=Path, required=True, help="retrieval JSONL over the pinned 600 (exp-014's)")
    d.add_argument("--source-name", default="exp-014/retrieval/s2_pinned600_imbalanced_rerank_top5.jsonl")
    d.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("filter")
    f.add_argument("--manifest", type=Path, required=True)
    f.add_argument("--input", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "draw":
        ids = [str(json.loads(l)["query_id"]) for l in args.pinned.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(ids) != 600 or len(set(ids)) != 600:
            raise SystemExit(f"{args.pinned}: {len(ids)} rows / {len(set(ids))} ids, expected the pinned 600")
        m = manifest(ids, source=args.source_name, source_sha256=file_sha256(args.pinned))
        args.out.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}: {m['n']} ids {m['per_hop_counts']}, ids_sha256 {m['ids_sha256']}")
    else:
        rep = filter_file(args.manifest, args.input, args.out)
        print(f"[exp-040] subset {rep['action']}: {rep['out']} ({rep['rows']} rows {rep['per_hop']}, "
              f"sha256 {rep['out_sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
