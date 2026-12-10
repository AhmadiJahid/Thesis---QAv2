# 0049 — exp-043: post-hoc mechanical compile repair of exp-039's stored MetaQA decompositions

- **Status:** accepted (lead session, 2026-12-09). That the repair is done is **Jahid's decision**
  (below); how it works is the implementer's, under his free hand on technical work, and his to
  reverse. Written and committed **before any EM was computed with the repaired compiler.**
- **Amends** nothing. ADR [0045](./0045-metaqa-direct-kg-evaluation-eval-set-and-metric-mapping.md)
  stays in force: exp-039's strict compile-execute result is the pre-registered headline; exp-043 is
  a labelled post-hoc analysis beside it.
- **Context:** exp-039 (Colab L4, 2026-12-09, strict mode) lost many items to compile failures:
  qwen_prompted compiled 522/750, mistral_prompted 493/750, mistral_ft 9/750 and qwen_ft 4/750
  (the two MuSiQue adapters write MuSiQue's `entity >> relation` label form, which no compiler
  template parses). ADR 0045 item 6 named this risk in advance (the compiler's templates follow
  MetaQA's wording, which only the prompted arms see).

## Decided by Jahid (2026-12-09)

1. "Where the parsing or something mechanical was incorrect, redo only that part by fixing what was
   breaking, so we can compare our numbers with the state of the art, at least with our metrics."
   So: re-compile and re-execute the **stored** decompositions with a repaired parser. No new
   decoding. The rules below are the implementer's reading of "mechanical".

## Implementer's decisions

2. **The repair is a text layer in front of the unchanged compiler.**
   `scripts/metaqa_compile_repair.py` rewrites a decomposition's text into wording that
   `scripts/evaluate_decompositions.py` already compiles. The compiler, the executor, the strict
   config (`configs/metaqa_compile_execute_eval250.json`), the scorer and
   `scripts/metaqa_arm_report.py` are **not changed**, so exp-039 reproduces byte for byte
   (checked: a local re-run of the strict compile-execute on the four stored `results.json` files
   gives the Colab counts). The repaired text and the stored text are both kept per item.
3. **Scope: only items with no answer set.** An item passes through the repair only if, in the
   strict exp-039 run, it failed to compile or failed to execute. Every item that executed keeps its
   decomposition byte-identical, so a repair can add EM and can never remove it. A compiled item
   that executed to a wrong answer is not touched, even if a parse error caused it: finding those
   would need the gold answer. This understates what a full parser fix would recover.
4. **Repair classes** (one rule list, frozen at the commit that adds this ADR; one hand-written unit
   test per rule in `tests/test_metaqa_compile_repair.py`):
   - (a) `musique_arrow`: `S >> P`. P maps to a MetaQA relation by keyword (`ARROW_RELATIONS`:
     cast member / present in work / actor -> starred_actors; director -> directed_by;
     screenwriter / writer / author / screenplay -> written_by; genre -> has_genre; publication /
     release date / year -> release_year; language -> in_language; main subject / about / tags ->
     has_tags). Unmapped labels (instance of, followed by, filmography, work, occupation, ...) stay
     and still fail. **Direction:** the form has no direction in its wording, so it is read as the
     relation edge between S and the answer, in the only direction the bipartite KB admits: a named
     S that is a movie (a subject in kb.txt) gives its values; any other named S gives the movies
     with S as that value; for `[#k] >> P` the projection wording is used when step k produces
     movies, else the reverse wording (the unchanged strict compiler decides which one type-checks).
     The last case is a type repair like ADR 0045's lenient mode, so it is counted
     (`exp043_arrow_ref_reversed_steps`) and a **sensitivity** row scores those items as failures.
   - (b) `template`: natural wordings no compiler template covers, rewritten to the compiler's own
     wording for the same relation and direction ("Which films did X direct?", "Which films were
     written by X?", "Which actors starred in M?", "Who is listed as the screenwriter for [#1]?",
     "What are the main languages in [#1]?", "Who wrote the script for M?", "[#1] also directed
     which movies", "What other films share directors with M?" **only** right after a step that
     asked for M's directors, ...).
   - (c) `relation_synonym`: relation words missing from the compiler's keyword list ("stars in",
     "release", "come out", "co-wrote", "can be described by", "sort of film", ...).
   - `format`: scaffold labels the model continued into ("Answer:", "Task:", ...) are cut as ADR
     0039 does for MuSiQue; empty step lines dropped; a bare `#k` and "[result of step k]" become
     `[#k]`; a bracketed non-placeholder name loses its brackets.
   - `noop_step`: a step that only names an entity ("Who is X?", "What film is M?", "Who is
     [#2]?", "What is the title of the movie?") maps to no relation; it is dropped and a later
     `[#k]` pointing at it is replaced by the entity it named. This changes the step count, so it is
     its own class, reported separately.
   - `implicit_ref`: "those films" / "these movies" in a step with no placeholder -> `[#k-1]`.
   - (d) `type_mismatch` of natural wording: **not repaired** (no mechanical case was found on the
     dev split beyond the arrow reading above).
5. **Never repaired:** wrong hop count (an extra or missing hop, a two-hop step on its own), wrong
   order, wrong entity, wrong relation, steps restating the question, yes/no and "for each" steps,
   `[#0]` references, steps whose relation is unstated (`>> filmography`, `>> work`).
6. **Gold-blind development on a fixed dev split.** `experiments/exp-043/dev_split.json` (committed
   before any failure text was read) draws 83 of the 250 items per hop with
   `random.Random(f"exp-043-dev-{hop}")`; the other 167 per hop are held out. The rules were
   written by reading only the dev items' compile- and execution-failure dumps (decomposition text,
   error class, and the question line the dump carries) for all four arms, and the gold-free
   compile/execute status of the repaired dev items. Before this commit no EM, any-hit or RHits@1 of
   a repaired decomposition was computed and no gold answer was read for rule writing (the only EM
   seen was exp-039's own, reproduced locally); held-out failure text was never displayed. No rule
   reads the question.
7. **Frozen evaluation** (`experiments/exp-043/run.sh`, `scripts/exp043_report.py`):
   - the four stored `results.json` (sha256 pinned in run.sh) and exp-039's oracle;
   - BEFORE = strict compile-execute of the stored text; AFTER = the same run on the repaired copy;
   - per arm x hop x split (all / dev / held-out): EM, any-hit, RHits@1, compile and execute rate,
     with `metaqa_arm_report.py`'s definitions and 10,000-draw seeded (42) bootstrap CIs;
   - repaired-item counts per class and per hop (touched, text changed, newly compiled / executed /
     EM, lost EM, which must be 0);
   - sensitivity: AFTER EM with every reversed `[#k] >> P` item scored 0;
   - exp-039's pre-declared family (mistral_ft vs mistral_prompted, qwen_ft vs qwen_prompted, per
     hop, exact McNemar on EM, Holm m = 6) recomputed on BEFORE and run on AFTER as a **secondary,
     labelled** family. It does not replace the exp-039 primary.
   - **Overfitting flag (pre-declared, arbitrary threshold):** for an arm, if the held-out EM gain
     (after minus before, all hops) is below half the dev EM gain, the rules are reported as
     overfit to the dev split for that arm.
8. **Comparison with published results** follows `experiments/exp-039/literature.md`: an EM is
   never placed in a Hits@1 column; RHits@1 and any-hit sit beside Hits@1 / hit-rate rows; each row
   is marked supervised / training-free / fine-tuned with its backbone size; the comparison is
   directional (our 250-per-hop sample vs their full test sets).

## Consequences

- exp-039's numbers do not change; every exp-043 number is labelled post-hoc.
- The repaired numbers measure "stored decompositions under a parser that accepts their wording",
  which is closer to what each decomposer meant, but the rule list was written after seeing dev
  failures. The dev / held-out split is the check on that.
- The arrow direction reading and the no-op drop are interpretive; both are counted per item so a
  reader can discount them.

## Alternatives considered

- **Re-decode with a MetaQA-wording prompt or adapter.** New decoding; out of scope (Jahid's ask is
  to redo only the broken part).
- **Edit `evaluate_decompositions.py`.** Would change exp-039's strict mode and its reproducibility.
- **Repair every item, not only failures.** Would let the repair move items that already scored,
  and finding mis-parsed executed items needs gold.
- **Strict MuSiQue direction for `>>`** (`S >> P` = P of S only). Then "Jack Cardiff >> director"
  (the adapter's way of writing "films Jack Cardiff directed") is a type error and nearly every
  adapter decomposition fails again. Rejected; the reversed placeholder case is kept visible through
  the sensitivity row instead.
