#!/usr/bin/env python3
"""exp-048 (ADR 0054): per-item wording strata of the NTM set, fixed before any decode.

Each of the 750 NTM items gets one stratum, computed from the question text only (no decode, no
answer):

- ``unchanged``: the NTM question equals its vanilla question after normalisation (brackets removed,
  case and whitespace folded). MetaQA's round trip left the wording as it was.
- ``changed_train_wording``: changed, but its wording (topic entity masked as ``[E]``, lower-cased,
  whitespace folded) is one of the wordings of the vanilla MetaQA **train** questions of the same hop.
- ``changed_new_wording``: changed, and its wording is no train wording of that hop.

It also counts, at 1 hop, how many questions exp-046's frozen step templates T
(``configs/metaqa_step_templates_exp046.json``, train wordings) match when the whole question is
offered as one step: on vanilla eval250 that is every item (exp-046 review), so the count on the
NTM wording says how far T's coverage carries to paraphrases before any decode.

Inputs: the committed exp-048 manifest; the vanilla and NTM ``qa_test.txt`` files it pins; the vanilla
``qa_train.txt`` files of the pinned mirror revision (sha256 checked). Output (committed; strata and
counts, no text): ``experiments/exp-048/wording_strata.json``.

    python scripts/exp048_wording_strata.py --out experiments/exp-048/wording_strata.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_metaqa_eval_set import normalize_text, parse_line  # noqa: E402
from exp045_exemplar_check import TRAIN_SHA256  # noqa: E402
from run_config import load_paths, require, resolve_path  # noqa: E402

HOPS = (1, 2, 3)
NTM_MANIFEST = "experiments/exp-048/eval_set_manifest.json"
STRATA = ("unchanged", "changed_train_wording", "changed_new_wording")
BRACKET_RX = re.compile(r"\[[^\]]+\]")


def wording(bracketed_question: str) -> str:
    """The question's wording: its bracketed topic entity masked as [E], lower-cased, whitespace folded."""
    return re.sub(r"\s+", " ", BRACKET_RX.sub("[E]", bracketed_question, count=1)).strip().lower()


def stratum(van_q: str, ntm_q: str, train_wordings: set) -> str:
    """van_q / ntm_q are the bracketed source questions of one aligned line."""
    if normalize_text(van_q) == normalize_text(ntm_q):
        return "unchanged"
    return "changed_train_wording" if wording(ntm_q) in train_wordings else "changed_new_wording"


def _lines(p: Path) -> list[str]:
    return [ln for ln in p.read_bytes().decode("utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from metaqa_step_fallback import StepTemplates  # numpy only; no torch
    paths = load_paths("paths.json")
    data_root = Path(paths["data_root_resolved"])
    man = json.loads((_REPO_ROOT / NTM_MANIFEST).read_text(encoding="utf-8"))
    van_dir = resolve_path(require(paths, "datasets.metaqa_vanilla_dir"), data_root)
    ntm_dir = resolve_path(require(paths, "datasets.metaqa_ntm_dir"), data_root)
    t_cfg_path = _REPO_ROOT / "configs" / "metaqa_step_templates_exp046.json"
    templates = StepTemplates(json.loads(t_cfg_path.read_text(encoding="utf-8")))

    out: dict = {"ntm_manifest": NTM_MANIFEST,
                 "ntm_manifest_sha256_lf": hashlib.sha256((_REPO_ROOT / NTM_MANIFEST).read_bytes()
                                                          .replace(b"\r\n", b"\n")).hexdigest(),
                 "strata_definition": {s: d for s, d in zip(STRATA, (
                     "NTM question == vanilla question after normalisation",
                     "changed; masked wording is a vanilla train wording of the same hop",
                     "changed; masked wording is no vanilla train wording of the same hop"))},
                 "hops": {}}
    for h in HOPS:
        hm = man["hops"][str(h)]
        train_p = van_dir / f"{h}-hop" / "vanilla" / "qa_train.txt"
        raw = train_p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256[h]:
            raise SystemExit(f"{train_p}: sha256 differs from the pinned train file")
        train = {wording(ln.split("\t")[0]) for ln in raw.decode("utf-8").splitlines() if ln.strip()}
        van = _lines(van_dir / hm["source_file"])
        ntm = _lines(ntm_dir / hm["paraphrase_file"])
        for p, key in ((van_dir / hm["source_file"], "source_sha256"), (ntm_dir / hm["paraphrase_file"], "paraphrase_sha256")):
            if hashlib.sha256(p.read_bytes()).hexdigest() != hm[key]:
                raise SystemExit(f"{p}: sha256 differs from the manifest's")
        labels, t_van, t_ntm = [], 0, 0
        for i in hm["line_indices_0based"]:
            vq, nq = van[i].split("\t")[0], ntm[i].split("\t")[0]
            labels.append(stratum(vq, nq, train))
            if h == 1:
                t_van += templates.match(parse_line(van[i])[0]) is not None
                t_ntm += templates.match(parse_line(ntm[i])[0]) is not None
        if [lab == "unchanged" for lab in labels] != hm["text_equal_vanilla_normalised"]:
            raise SystemExit(f"hop {h}: 'unchanged' stratum disagrees with the manifest")
        rec = {"train_wordings": len(train), "counts": {s: labels.count(s) for s in STRATA},
               "ntm_distinct_wordings": len({wording(ntm[i].split("\t")[0]) for i in hm["line_indices_0based"]}),
               "strata": labels}
        if h == 1:
            rec["t_templates_match_whole_question"] = {"vanilla": t_van, "ntm": t_ntm, "of": len(labels),
                                                       "templates_config": "configs/metaqa_step_templates_exp046.json"}
        out["hops"][str(h)] = rec
        print(f"hop {h}: {rec['counts']}" + (f"; T matches the question: vanilla {t_van}, NTM {t_ntm} of 250" if h == 1 else ""))
    out["counts_all_hops"] = dict(sum((Counter(out["hops"][str(h)]["counts"]) for h in HOPS), Counter()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
