"""exp-043 (ADR 0049): one hand-written example per repair rule in scripts/metaqa_compile_repair.py.

Each test feeds a decomposition the unchanged exp-039 strict compiler rejects (or mis-executes),
checks the repaired text, and runs it through the UNCHANGED compiler and executor on a toy KB.
Also pins what must NOT be repaired (reasoning errors, unmapped relations). No data root.

Run::

    python -m unittest tests.test_metaqa_compile_repair
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluate_decompositions import (  # noqa: E402
    TypeMismatchError,
    build_reverse_index,
    compile_decomposition,
    exec_ops,
)
from kg import build_metaqa_kg  # noqa: E402
from metaqa_compile_repair import (  # noqa: E402
    FWD,
    REV_NAMED,
    REV_REF,
    arrow_relation,
    kb_movies,
    repair_decomposition,
)

KB = """Glass Harbor|directed_by|Ada Mireles
Glass Harbor|written_by|Cy Okafor
Glass Harbor|starred_actors|Dara Volkov
Glass Harbor|has_genre|Mystery
Glass Harbor|release_year|1999
Glass Harbor|in_language|French
Glass Harbor|has_tags|lighthouse
Winter Marbles|directed_by|Ada Mireles
Winter Marbles|starred_actors|Dara Volkov
Winter Marbles|written_by|Eli Brandt
Winter Marbles|has_genre|Drama
Winter Marbles|release_year|2004
Paper Lanterns|starred_actors|Dara Volkov
Paper Lanterns|directed_by|Fay Lund
Paper Lanterns|has_genre|Comedy
"""


class RepairRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        kb = Path(cls.tmp.name) / "kb.txt"
        kb.write_text(KB, encoding="utf-8")
        cls.kg = build_metaqa_kg(kb)
        cls.rev = build_reverse_index(cls.kg)
        cls.movies = kb_movies(cls.kg)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    # helpers
    def repair(self, dec: str):
        return repair_decomposition(dec, self.movies)

    def run_strict(self, dec: str) -> set:
        ops = compile_decomposition(dec, strict=True)
        return {self.kg.id_to_entity[i] for i in exec_ops(self.kg, self.rev, ops, exclude_topic=True)}

    def assert_fails_before(self, dec: str) -> None:
        with self.assertRaises(Exception):
            self.run_strict(dec)

    def check(self, dec: str, expected_text: str, expected_classes: list, expected_answer: set,
              fails_before: bool = True) -> None:
        if fails_before:
            self.assert_fails_before(dec)
        new, fired = self.repair(dec)
        self.assertEqual(new, expected_text)
        self.assertEqual(fired, expected_classes)
        self.assertEqual(self.run_strict(new), expected_answer)

    # ---- the canonical wordings compile to the intended op (strict, toy KB)
    def test_canonical_wordings_compile(self) -> None:
        self.assertEqual(self.run_strict(FWD["directed_by"].format(x="Glass Harbor")), {"Ada Mireles"})
        self.assertEqual(self.run_strict(FWD["written_by"].format(x="Glass Harbor")), {"Cy Okafor"})
        self.assertEqual(self.run_strict(FWD["starred_actors"].format(x="Glass Harbor")), {"Dara Volkov"})
        self.assertEqual(self.run_strict(FWD["has_genre"].format(x="Glass Harbor")), {"Mystery"})
        self.assertEqual(self.run_strict(FWD["release_year"].format(x="Glass Harbor")), {"1999"})
        self.assertEqual(self.run_strict(FWD["in_language"].format(x="Glass Harbor")), {"French"})
        self.assertEqual(self.run_strict(FWD["has_tags"].format(x="Glass Harbor")), {"lighthouse"})
        self.assertEqual(self.run_strict(REV_NAMED["directed_by"].format(x="Ada Mireles")), {"Glass Harbor", "Winter Marbles"})
        self.assertEqual(self.run_strict(REV_NAMED["written_by"].format(x="Eli Brandt")), {"Winter Marbles"})
        self.assertEqual(self.run_strict(REV_NAMED["starred_actors"].format(x="Dara Volkov")),
                         {"Glass Harbor", "Winter Marbles", "Paper Lanterns"})
        self.assertEqual(self.run_strict(REV_NAMED["has_tags"].format(x="lighthouse")), {"Glass Harbor"})
        # placeholder forms
        first = "1. Who directed Glass Harbor?\n2. "
        for rel, ans in (("directed_by", {"Winter Marbles"}),):
            self.assertEqual(self.run_strict(first + REV_REF[rel].format(x="[#1]")), ans)
        movies = "1. What movies did Ada Mireles direct?\n2. "
        self.assertEqual(self.run_strict(movies + FWD["has_genre"].format(x="[#1]")), {"Mystery", "Drama"})
        self.assertEqual(self.run_strict(movies + FWD["release_year"].format(x="[#1]")), {"1999", "2004"})
        self.assertEqual(self.run_strict(movies + FWD["has_tags"].format(x="[#1]")), {"lighthouse"})
        self.assertEqual(self.run_strict(movies + FWD["in_language"].format(x="[#1]")), {"French"})
        # value-placeholder reverse wordings compile to MOVIES_WITH_VALUE on the right relation
        for rel in ("has_genre", "release_year", "in_language", "has_tags", "starred_actors", "written_by"):
            ops = compile_decomposition("1. What genre is Paper Lanterns?\n2. " + REV_REF[rel].format(x="[#1]"), strict=True)
            self.assertEqual((ops[1].op, ops[1].relation, ops[1].ref_step), ("MOVIES_WITH_VALUE", rel, 1), rel)

    # ---- format
    def test_format_scaffold_label_cut(self) -> None:
        dec = ("1. Who directed Glass Harbor?\n2. What other movies did [#1] direct?\n\nAnswer:\n"
               "1. Who directed Glass Harbor?\n2. What other movies did [#1] direct?")
        new, fired = self.repair(dec)
        self.assertEqual(new, "1. Who directed Glass Harbor?\n2. What other movies did [#1] direct?")
        self.assertIn("format", fired)
        self.assertEqual(self.run_strict(new), {"Winter Marbles"})

    def test_format_bare_hash_ref(self) -> None:
        self.check("1. What movies did Ada Mireles direct?\n2. who are the actors in #1",
                   "1. What movies did Ada Mireles direct?\n2. Who starred in [#1]?", ["format", "template"], {"Dara Volkov"})

    def test_format_result_of_step(self) -> None:
        new, fired = self.repair("1. Who directed Glass Harbor?\n2. What other movies did [result of step 1] direct?")
        self.assertEqual(new, "1. Who directed Glass Harbor?\n2. What other movies did [#1] direct?")
        self.assertEqual(fired, ["format"])

    def test_format_bracketed_name(self) -> None:
        self.check("1. Who wrote [Glass Harbor]?", "1. Who wrote Glass Harbor?", ["format"], {"Cy Okafor"})

    def test_format_empty_step_dropped(self) -> None:
        new, fired = self.repair("1. Who directed Glass Harbor?\n2.")
        self.assertEqual(new, "1. Who directed Glass Harbor?")
        self.assertEqual(fired, ["format"])

    # ---- no-op steps
    def test_noop_who_is_named_entity(self) -> None:
        self.check("1. Who is Ada Mireles?\n2. What movies did [#1] direct?",
                   "1. What movies did Ada Mireles direct?", ["noop_step"], {"Glass Harbor", "Winter Marbles"})

    def test_noop_what_film_is(self) -> None:
        self.check("1. What film is Glass Harbor?\n2. Who wrote [#1]?", "1. Who wrote Glass Harbor?", ["noop_step"], {"Cy Okafor"})

    def test_noop_title_of_movie_unreferenced(self) -> None:
        self.check("1. What is the title of the movie?\n2. Who directed Glass Harbor?",
                   "1. Who directed Glass Harbor?", ["noop_step"], {"Ada Mireles"})

    def test_noop_who_is_placeholder_at_end(self) -> None:
        new, fired = self.repair("Glass Harbor >> director\nWho is #1 ?")
        self.assertEqual(new, "1. Who directed Glass Harbor?")
        self.assertEqual(fired, ["format", "noop_step", "musique_arrow"])
        self.assertEqual(self.run_strict(new), {"Ada Mireles"})

    def test_noop_not_a_relation_step(self) -> None:
        # "Who is the writer of M?" names a relation: it is a real step, not a no-op.
        new, fired = self.repair("1. Who is the writer of Glass Harbor?")
        self.assertNotIn("noop_step", fired)
        # a garbled lower-case question is not taken for an identity step
        new, fired = self.repair("1. who was in glass harbor with dara volkov\n2. Who directed [#1]?")
        self.assertNotIn("noop_step", fired)

    # ---- implicit references
    def test_implicit_those_movies(self) -> None:
        self.check("1. What movies did Ada Mireles direct?\n2. What were the release dates of those movies?",
                   "1. What movies did Ada Mireles direct?\n2. When was [#1] released?",
                   ["implicit_ref", "template"], {"1999", "2004"})

    # ---- relation synonyms
    def test_synonym_stars_in(self) -> None:
        self.check("1. Who stars in Paper Lanterns?", "1. Who starred in Paper Lanterns?", ["relation_synonym"], {"Dara Volkov"})

    def test_synonym_release(self) -> None:
        self.check("1. What movies did Ada Mireles direct?\n2. When did [#1] release?",
                   "1. What movies did Ada Mireles direct?\n2. When was [#1] released?",
                   ["relation_synonym", "template"], {"1999", "2004"})

    def test_synonym_come_out(self) -> None:
        new, fired = self.repair("1. What year did Glass Harbor come out?")
        self.assertEqual(new, "1. When was Glass Harbor released?")
        self.assertEqual(self.run_strict(new), {"1999"})

    def test_synonym_co_wrote(self) -> None:
        self.check("1. What movies did Ada Mireles direct?\n2. Who co-wrote [#1]?",
                   "1. What movies did Ada Mireles direct?\n2. Who wrote [#1]?",
                   ["relation_synonym"], {"Cy Okafor", "Eli Brandt"},
                   fails_before=False)  # cosmetic: the compiler's word boundary already finds "wrote" after "co-"

    def test_synonym_described_by(self) -> None:
        self.check("1. Which films can be described by lighthouse?", "1. What movies are about lighthouse?",
                   ["relation_synonym", "template"], {"Glass Harbor"})

    def test_synonym_sort_of_film(self) -> None:
        self.check("1. What sort of film is Paper Lanterns?", "1. What genre is Paper Lanterns?", ["relation_synonym"], {"Comedy"})

    # ---- templates
    def test_template_which_films_did_direct(self) -> None:
        self.check("1. Which films did Ada Mireles direct?", "1. What movies did Ada Mireles direct?", ["template"],
                   {"Glass Harbor", "Winter Marbles"})

    def test_template_films_written_by(self) -> None:
        self.check("1. Which films were written by Eli Brandt?", "1. What movies did Eli Brandt write?", ["template"],
                   {"Winter Marbles"})

    def test_template_which_films_starred(self) -> None:
        self.check("1. Which films starred Dara Volkov?\n2. Who directed [#1]?",
                   "1. What movies did Dara Volkov star in?\n2. Who directed [#1]?", ["template"],
                   {"Ada Mireles", "Fay Lund"})

    def test_template_what_did_x_direct(self) -> None:
        self.check("1. What did Fay Lund direct?", "1. What movies did Fay Lund direct?", ["template"], {"Paper Lanterns"})

    def test_template_was_a_writer_on(self) -> None:
        self.check("1. What films was Eli Brandt a writer on?", "1. What movies did Eli Brandt write?", ["template"],
                   {"Winter Marbles"})

    def test_template_movie_is_x_in(self) -> None:
        self.check("1. What movies is Dara Volkov in?", "1. What movies did Dara Volkov star in?", ["template"],
                   {"Glass Harbor", "Winter Marbles", "Paper Lanterns"})

    def test_template_a_film_directed_by(self) -> None:
        self.check("1. What is a film directed by Fay Lund?", "1. What movies did Fay Lund direct?", ["template"],
                   {"Paper Lanterns"})

    def test_template_name_of_film_x_starred_in(self) -> None:
        self.check("1. What is the name of the film Dara Volkov starred in?\n2. Who directed [#1]?",
                   "1. What movies did Dara Volkov star in?\n2. Who directed [#1]?", ["template"], {"Ada Mireles", "Fay Lund"})

    def test_template_placeholder_also_directed(self) -> None:
        self.check("1. Who directed Glass Harbor?\n2. [#1] also directed which movies",
                   "1. Who directed Glass Harbor?\n2. What movies did [#1] direct?", ["template"], {"Winter Marbles"})

    def test_template_placeholder_also_appears_in(self) -> None:
        self.check("1. Who starred in Glass Harbor?\n2. [#1] also appears in which films",
                   "1. Who starred in Glass Harbor?\n2. What movies did [#1] star in?",
                   ["relation_synonym", "template"], {"Winter Marbles", "Paper Lanterns"})

    def test_template_which_actors_starred_in(self) -> None:
        self.check("1. Which actors starred in the film Paper Lanterns?", "1. Who starred in the film Paper Lanterns?",
                   ["template"], {"Dara Volkov"})

    def test_template_listed_as_screenwriter_for(self) -> None:
        self.check("1. Who is listed as the screenwriter for Glass Harbor?", "1. Who wrote Glass Harbor?", ["template"],
                   {"Cy Okafor"})

    def test_template_was_written_by(self) -> None:
        self.check("1. Who was Glass Harbor written by?", "1. Who wrote Glass Harbor?", ["template"], {"Cy Okafor"})

    def test_template_wrote_the_script_for(self) -> None:
        # compiles before, but executes "the script for Glass Harbor" as a movie name (entity_not_in_kb)
        new, fired = self.repair("1. Who wrote the script for Glass Harbor?")
        self.assertEqual(new, "1. Who wrote Glass Harbor?")
        self.assertEqual(fired, ["template"])
        self.assertEqual(self.run_strict(new), {"Cy Okafor"})

    def test_template_main_languages_in(self) -> None:
        self.check("1. What are the main languages in Glass Harbor?", "1. What language is Glass Harbor in?", ["template"],
                   {"French"})

    def test_template_genre_for_the_movie(self) -> None:
        self.check("1. What is the genre for the movie Paper Lanterns?", "1. What genre is the movie Paper Lanterns?",
                   ["template"], {"Comedy"})

    def test_template_genres_fall_under(self) -> None:
        self.check("1. What genres does Winter Marbles fall under?", "1. What genre is Winter Marbles?", ["template"],
                   {"Drama"})

    def test_template_what_is_m_about(self) -> None:
        self.check("1. What is Glass Harbor about?", "1. What are the tags of Glass Harbor?", ["template"], {"lighthouse"})

    def test_template_words_describe_what_m_is_about(self) -> None:
        self.check("1. Which words describe what Glass Harbor is about?", "1. What are the tags of Glass Harbor?",
                   ["template"], {"lighthouse"})

    def test_template_share_directors_after_director_step(self) -> None:
        self.check("1. Who directed Glass Harbor?\n2. What other films share directors with Glass Harbor?\n3. Who wrote [#2]?",
                   "1. Who directed Glass Harbor?\n2. What movies did [#1] direct?\n3. Who wrote [#2]?",
                   ["template"], {"Eli Brandt"})

    def test_template_share_without_previous_step_not_repaired(self) -> None:
        # a two-hop step on its own: repairing it would add a step (hop count) -> left as is
        dec = "1. What films share directors with Glass Harbor?\n2. Who wrote [#1]?"
        new, fired = self.repair(dec)
        self.assertEqual(new, dec)
        self.assertEqual(fired, [])

    # ---- the MuSiQue >> form
    def test_arrow_relation_map(self) -> None:
        for label, rel in (("cast member", "starred_actors"), ("present in work", "starred_actors"),
                           ("director", "directed_by"), ("director of work", "directed_by"),
                           ("screenwriter", "written_by"), ("author", "written_by"), ("screen play", "written_by"),
                           ("genre", "has_genre"), ("publication date", "release_year"), ("release year", "release_year"),
                           ("original language of film or TV show", "in_language"),
                           ("languages spoken, written or signed", "in_language"), ("main subject", "has_tags")):
            self.assertEqual(arrow_relation(label), rel, label)
        for label in ("instance of", "followed by", "filmography", "work", "occupation", "father", "notable work",
                      "location of death", "educated at"):
            self.assertIsNone(arrow_relation(label), label)

    def test_arrow_movie_subject_forward(self) -> None:
        self.check("Glass Harbor >> director", "1. Who directed Glass Harbor?", ["musique_arrow"], {"Ada Mireles"})

    def test_arrow_person_subject_reverse(self) -> None:
        self.check("Eli Brandt >> screenwriter", "1. What movies did Eli Brandt write?", ["musique_arrow"],
                   {"Winter Marbles"})

    def test_arrow_chain_movies_then_projection(self) -> None:
        # "Fred Schepisi >> director / who acted in #1 movies"-style: person -> movies -> cast
        self.check("Fay Lund >> director\nwho acted in #1 movies",
                   "1. What movies did Fay Lund direct?\n2. Who starred in [#1] movies?",
                   ["format", "musique_arrow", "template"], {"Dara Volkov"})

    def test_arrow_placeholder_projection_and_reverse(self) -> None:
        # movie -> cast -> their other movies: [#1] holds people, so "#1 >> present in work" reverses
        refs: list = []
        new, fired = repair_decomposition("Glass Harbor >> cast member\n#1 >> present in work", self.movies, refs)
        self.assertEqual(new, "1. Who starred in Glass Harbor?\n2. What movies did [#1] star in?")
        self.assertEqual(refs, [2])
        self.assertEqual(self.run_strict(new), {"Winter Marbles", "Paper Lanterns"})
        # person -> movies -> genres: [#1] holds movies, so "#1 >> genre" projects (no reversal)
        refs = []
        new, _ = repair_decomposition("Ada Mireles >> director\n#1 >> genre", self.movies, refs)
        self.assertEqual(new, "1. What movies did Ada Mireles direct?\n2. What genre is [#1]?")
        self.assertEqual(refs, [])
        self.assertEqual(self.run_strict(new), {"Mystery", "Drama"})

    def test_arrow_unmapped_label_left_failing(self) -> None:
        new, fired = self.repair("Glass Harbor >> instance of")
        self.assertEqual((new, fired), ("Glass Harbor >> instance of", []))
        with self.assertRaises(Exception):
            self.run_strict(new)

    def test_arrow_extra_hop_is_not_repaired_away(self) -> None:
        # a 1-hop question answered with two steps (a reasoning error) stays two steps
        new, _ = self.repair("Dara Volkov >> present in work\n#1 >> cast member")
        self.assertEqual(new, "1. What movies did Dara Volkov star in?\n2. Who starred in [#1]?")

    # ---- what is never repaired
    def test_type_mismatch_natural_wording_kept(self) -> None:
        dec = "1. Who starred in movies with Dara Volkov?\n2. What genres are [#1] in?"
        new, _ = self.repair(dec)
        self.assertIn("[#1]", new)
        with self.assertRaises(Exception):
            compile_decomposition(new, strict=True)

    def test_no_rule_returns_input(self) -> None:
        dec = "1. Who directed [#0]?\n2. What other movies did [#1] direct?"
        self.assertEqual(self.repair(dec), (dec, []))


if __name__ == "__main__":
    unittest.main()
