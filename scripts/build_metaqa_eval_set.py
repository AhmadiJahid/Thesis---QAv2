#!/usr/bin/env python3
"""Draw the pinned MetaQA evaluation set (exp-039, ADR 0045) from the vanilla test split.

Reads ``{hop}-hop/vanilla/qa_test.txt`` (official MetaQA format: ``question<TAB>a1|a2``,
topic entity in square brackets), verifies every source file against the sha256 and
line count pinned in the config, drops question texts that occur more than once within a
hop (the scorer keys gold by question text, so a repeated text with a different answer
set cannot be scored), and draws ``n_per_hop`` lines per hop with one seeded RNG.

Writes, under the data root (never git):
  - ``refined_{hop}hop.txt`` / ``answers_{hop}hop.txt`` in the legacy line format the
    decomposer and the compile-execute scorer already read (brackets removed),
  - ``topics_{hop}hop.txt``: the bracketed topic entity, line-aligned.
Writes to ``--manifest`` (committed): source sha256s, the drawn 0-based line indices and
a sha256 per question text, so the set is identified without committing its text.

Optional ``exclude_manifest`` (config key; exp-047, ADR 0053): a committed manifest of an earlier
draw from the same source files. Its lines are re-read from the source and checked against the
manifest's question sha256s, then every line of this draw's eligible pool is dropped if it is one
of those lines (same hop) or if its normalised question text equals one of their texts (any hop);
the drawn set is asserted to share no line and no normalised text with it. Without the key the
draw, the files and the manifest are exactly what they were (exp-039's manifest reproduces).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from run_artifacts import now_iso  # noqa: E402
from run_config import load_config, load_paths, require, resolve_path  # noqa: E402
from seeding import new_rng, set_global_seed  # noqa: E402

BRACKET_RX = re.compile(r"\[([^\]]+)\]")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_line(line: str) -> tuple[str, str, str]:
    """-> (question without brackets, topic entity, answer field)."""
    q, ans = line.rstrip("\r\n").split("\t")
    m = BRACKET_RX.search(q)
    if m is None:
        raise ValueError(f"no bracketed topic entity: {q!r}")
    return BRACKET_RX.sub(lambda mm: mm.group(1), q), m.group(1), ans


def normalize_text(q: str) -> str:
    """Case-, bracket- and whitespace-insensitive form (= prompt_variants.normalize_question)."""
    return re.sub(r"\s+", " ", q.replace("[", "").replace("]", "")).strip().lower()


def draw(lines: list[str], n: int, rng, exclude=None) -> tuple[list[int], int]:
    """Seeded draw of n line indices. ``exclude(i, question) -> bool`` drops further lines from the
    eligible pool AFTER the repeated-text rule; the second return value counts only that rule."""
    parsed = [parse_line(ln) for ln in lines]
    counts = Counter(p[0] for p in parsed)
    eligible = [i for i, p in enumerate(parsed) if counts[p[0]] == 1]
    n_dup = len(lines) - len(eligible)
    if exclude is not None:
        eligible = [i for i in eligible if not exclude(i, parsed[i][0])]
    picked = sorted(rng.sample(eligible, n))
    return picked, n_dup


def load_exclusion(manifest_path: Path, src_dir: Path, hops) -> tuple[dict, dict, set]:
    """-> (manifest, {hop: set(line indices)}, set(normalised question texts over all hops)).
    Every excluded line is re-read from the source and must hash to the manifest's question sha256."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    lines_by_hop, texts = {}, set()
    for hop in hops:
        h = man["hops"][str(hop)]
        raw = (src_dir / f"{hop}-hop" / "vanilla" / "qa_test.txt").read_bytes()
        if sha256_bytes(raw) != h["source_sha256"]:
            raise SystemExit(f"exclude_manifest {manifest_path}: hop {hop} source sha256 differs from the manifest's")
        lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        idx = [int(i) for i in h["line_indices_0based"]]
        qs = [parse_line(lines[i])[0] for i in idx]
        if [sha256_bytes(q.encode("utf-8")) for q in qs] != h["question_sha256"]:
            raise SystemExit(f"exclude_manifest {manifest_path}: hop {hop} questions do not hash to the manifest's")
        lines_by_hop[hop] = set(idx)
        texts |= {normalize_text(q) for q in qs}
    return man, lines_by_hop, texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="metaqa_eval_set.json")
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths_cfg = load_paths(require(cfg, "paths_config"))
    data_root = Path(paths_cfg["data_root_resolved"])
    seed = int(require(cfg, "seed"))
    set_global_seed(seed)
    rng = new_rng(seed)
    n = int(require(cfg, "n_per_hop"))
    src_dir = resolve_path(require(paths_cfg, "datasets." + require(cfg, "source_dir_key")), data_root)
    out_dir = resolve_path(require(paths_cfg, "datasets." + require(cfg, "output_dir_key")), data_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"created_utc": now_iso(), "seed": seed, "n_per_hop": n,
                "source": require(cfg, "source"), "hops": {}}
    excl_rel = cfg.get("exclude_manifest")
    excl_lines, excl_texts = {}, set()
    if excl_rel:
        excl_path = resolve_path(excl_rel, _REPO_ROOT)
        _, excl_lines, excl_texts = load_exclusion(excl_path, src_dir, require(cfg, "hops"))
        manifest["exclude_manifest"] = {"path": excl_rel, "sha256_lf": sha256_bytes(excl_path.read_bytes().replace(b"\r\n", b"\n")),
                                        "excluded_question_texts": len(excl_texts)}
    for hop in require(cfg, "hops"):
        pin = require(cfg, f"source_files.{hop}")
        path = src_dir / f"{hop}-hop" / "vanilla" / "qa_test.txt"
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        if digest != pin["sha256"] or len(lines) != int(pin["lines"]):
            raise SystemExit(f"{path}: sha256 {digest} / {len(lines)} lines does not match the pinned "
                             f"{pin['sha256']} / {pin['lines']}")
        if excl_rel:
            ex_lines = excl_lines[hop]
            picked, n_dup = draw(lines, n, rng,
                                 exclude=lambda i, q: i in ex_lines or normalize_text(q) in excl_texts)
        else:
            picked, n_dup = draw(lines, n, rng)
        rows = [parse_line(lines[i]) for i in picked]
        (out_dir / f"refined_{hop}hop.txt").write_text("".join(q + "\n" for q, _, _ in rows), encoding="utf-8")
        (out_dir / f"answers_{hop}hop.txt").write_text("".join(a + "\n" for _, _, a in rows), encoding="utf-8")
        (out_dir / f"topics_{hop}hop.txt").write_text("".join(t + "\n" for _, t, _ in rows), encoding="utf-8")
        manifest["hops"][str(hop)] = {
            "source_file": f"{hop}-hop/vanilla/qa_test.txt",
            "source_sha256": digest,
            "source_lines": len(lines),
            "excluded_repeated_question_text_lines": n_dup,
            "line_indices_0based": picked,
            "question_sha256": [sha256_bytes(q.encode("utf-8")) for q, _, _ in rows],
            "overlap_with_legacy_first_100_lines": sum(1 for i in picked if i < 100),
        }
        if excl_rel:
            ov_lines = sum(1 for i in picked if i in excl_lines[hop])
            ov_texts = sum(1 for q, _, _ in rows if normalize_text(q) in excl_texts)
            if ov_lines or ov_texts:
                raise SystemExit(f"hop {hop}: drawn set overlaps the excluded set ({ov_lines} lines, {ov_texts} texts)")
            manifest["hops"][str(hop)].update({
                "excluded_by_exclude_manifest_lines": sum(
                    1 for i, ln in enumerate(lines)
                    if i in excl_lines[hop] or normalize_text(parse_line(ln)[0]) in excl_texts),
                "overlap_with_exclude_manifest_lines": ov_lines,
                "overlap_with_exclude_manifest_question_texts": ov_texts,
            })
        print(f"hop {hop}: drew {len(picked)} of {len(lines)} (excluded {n_dup} repeated-text lines), "
              f"overlap with legacy first-100: {manifest['hops'][str(hop)]['overlap_with_legacy_first_100_lines']}")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest -> {args.manifest}; files -> {out_dir}")


if __name__ == "__main__":
    main()
