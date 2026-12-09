#!/usr/bin/env python3
"""exp-043 (ADR 0049): the fixed dev / held-out split of the exp-039 MetaQA eval set.

Per hop, a seeded draw of 83 of the 250 eval-set lines (about one third) is the DEV split, on
which the mechanical compile-repair rules are developed by reading compile-failure step text
only; the other 167 per hop are HELD-OUT. The split is drawn from the line positions of the
eval-set files (``metaqa/eval250/refined_{hop}hop.txt``) with ``random.Random(f"exp-043-dev-{hop}")``
and written as line indices plus a sha256 per question, so no dataset text enters git.

    python scripts/exp043_dev_split.py --out experiments/exp-043/dev_split.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from run_config import load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
N_PER_HOP = 250
N_DEV = 83


def draw(questions_by_hop: dict[int, list[str]]) -> dict:
    out: dict = {"n_dev_per_hop": N_DEV, "n_per_hop": N_PER_HOP,
                 "rng": 'random.Random(f"exp-043-dev-{hop}").sample(range(250), 83)', "hops": {}}
    for hop in HOPS:
        qs = questions_by_hop[hop]
        if len(qs) != N_PER_HOP:
            raise SystemExit(f"hop {hop}: expected {N_PER_HOP} questions, got {len(qs)}")
        idx = sorted(random.Random(f"exp-043-dev-{hop}").sample(range(N_PER_HOP), N_DEV))
        out["hops"][str(hop)] = {
            "dev_line_indices": idx,
            "dev_question_sha256": [hashlib.sha256(qs[i].encode("utf-8")).hexdigest() for i in idx],
        }
    return out


def load_dev_questions(split_path: Path, questions_by_hop: dict[int, list[str]]) -> set[str]:
    """The dev questions (text), checked against the recorded hashes."""
    split = json.loads(split_path.read_text(encoding="utf-8"))
    dev: set[str] = set()
    for hop in HOPS:
        cell = split["hops"][str(hop)]
        for i, h in zip(cell["dev_line_indices"], cell["dev_question_sha256"]):
            q = questions_by_hop[hop][i]
            if hashlib.sha256(q.encode("utf-8")).hexdigest() != h:
                raise SystemExit(f"hop {hop} line {i}: question hash differs from the split file")
            dev.add(q)
    return dev


def eval_questions() -> dict[int, list[str]]:
    paths = load_paths("paths.json")
    tpl = require(paths, "datasets.metaqa_eval250_questions_template")
    out = {}
    for hop in HOPS:
        f = resolve_path(tpl.format(hop=hop), Path(paths["data_root_resolved"]))
        out[hop] = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(json.dumps(draw(eval_questions()), indent=1) + "\n", encoding="utf-8")
    print(f"dev split -> {args.out}")


if __name__ == "__main__":
    main()
