"""Tests for src/engine/citation_guard.py.

Run from the repository root (standard library only):
    python -m unittest discover -s tests -v

Cases come from the live run of 29/11/2026 (eval_20261129). Answers there were
judged to cite pages "not in the retrieved sections". Checking each one against
the sources list showed two different problems:
- q055, q056 and q068 cite pages that ARE in the retrieved sections (the judge
  saw the passages without their page numbers). The guard must leave them alone.
- q009 and q014 have no page numbers in the text at all (their problem is what
  the answer says, not its page numbers). The guard must leave them alone.
- q035, q040, q069 and q070 cite pages that no retrieved section covers. The
  guard removes those references.
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "engine"))
import citation_guard as cg  # noqa: E402


def src(n, title, pages):
    return {"n": n, "title": title, "pages": pages}


ERASMUS = "Erasmus+ Programme Guide (2026)"
TKIT_CONFLICT = "T-Kit Youth transforming conflict"
SALTO_SUST = "SALTO-SUSTAINABILITY IN YOUTH WORK AND NONFORMAL EDUCATION"
TKIT4 = "T-Kit 4 — Intercultural Learning"
TKIT6 = "T-KIT 6 Training essentials"
ADAE = ("ALL DIFFERENT ALL EQUAL: Education Pack-Ideas, resources, methods and activities for "
        "non-formal intercultural education with young people and adults")

Q055_SOURCES = [src(1, ERASMUS, "p.198"), src(2, ERASMUS, "p.154"), src(3, TKIT_CONFLICT, "p.156"),
                src(4, ERASMUS, "pp.142-143"), src(5, SALTO_SUST, "p.18"), src(6, ERASMUS, "p.155"),
                src(7, ERASMUS, "p.345"), src(8, SALTO_SUST, "pp.4-5")]
Q055_TEXT = (
    "### **1. Reflect with participants (Erasmus+ Programme Guide, p.155)**  \n"
    "### **2. Reassess learning goals (T-Kit Youth transforming conflict, p.156)**  \n"
    "### **3. Pivot to alternative methods (SALTO-Sustainability, p.18)**  \n"
    "- **Role-play** (from Erasmus+ Guide, p.154): If a discussion is stagnating, switch.\n"
    "If the issue is logistical (e.g., timing, resources), the Erasmus+ Guide (p.142-143) "
    "emphasizes justifying changes.\n")

Q056_SOURCES = [src(1, SALTO_SUST, "pp.48-50"), src(2, SALTO_SUST, "pp.39-40"),
                src(4, SALTO_SUST, "pp.30-32"),
                src(5, "WYCS – Toolkit of Systematised Digital Tools Based on Digital Storytelling "
                       "and Digital Creative Text Writing (IO3)", "p.26")]
Q056_TEXT = (
    "### **1. Use Reflective Practices (SALTO-SUSTAINABILITY, pp. 48–50)**  \n"
    "### **3. Incorporate Creative Storytelling (WYCS Toolkit, p. 26)**  \n"
    "### **4. Use Dynamic Feedback Loops (SALTO-SUSTAINABILITY, pp. 30–32)**  \n")

Q068_SOURCES = [src(1, ERASMUS, "p.344"), src(2, ERASMUS, "p.181"), src(3, ERASMUS, "p.345"),
                src(4, "Music Talks – Manual of Methodologies for Music-Based Activities in "
                       "Non-Formal Education (V3)", "pp.47-51"),
                src(6, ERASMUS, "p.343")]
Q068_TEXT = (
    'Try the **"Living Library" method** described in the *Music Talks* manual '
    "(section 34, pp. 47–51), adapted for 16–17-year-olds, and active participation "
    "(as outlined in the *Erasmus+ Programme Guide* 2026, p. 343–345). It also serves the "
    "Youth Strategy's goal of fostering active participation (see *Erasmus+ Guide*, p. 181).\n")

Q009_TEXT = ("The retrieved passages do not describe year-on-year changes to the Programme Guide. "
             "Check the 'What is new' section of the 2026 Guide on the Commission's website.\n")
Q014_TEXT = ("Team building is a process that helps a group work together towards a shared aim, "
             "through activities that build trust and communication.\n")

Q040_SOURCES = [src(1, TKIT4, "pp.87-88"), src(2, TKIT6, "p.25"), src(3, TKIT4, "pp.40-41"),
                src(5, ADAE, "pp.188-189")]
Q040_TEXT = ('  - Ensure facilitators monitor group dynamics and keep a "self-questioning" attitude '
             "(*T-Kit 4*, p.86).  \n"
             "- Use the *One Equals One* activity (from *ALL DIFFERENT ALL EQUAL*, p.135) to "
             "highlight shared values.\n")

Q069_SOURCES = [src(1, "COMPASITO Manual for Human Rights Education with Children", "p.291"),
                src(6, "100 Ways to Energise Groups – Games to Use in Workshops, Meetings and the "
                       "Community (International HIV/AIDS Alliance, 2002)", "pp.1-2")]
Q069_TEXT = "**Source:** *100 Ways to Energise Groups* (p.4)  \nNext game.\n"

Q070_TEXT = ("**Activity:** *Put Yourself in Our Hands* (from **T-KIT 8**, pp.94–95)  \n"
             "Use the cycle from the **European Solidarity Corps Guide** (p.93–100) as a structure:\n")
Q070_SOURCES = [src(1, "T-KIT 8 : Social inclusion", "p.92"),
                src(2, "European Solidarity Corps Guide – 2026 Call", "p.35")]

Q035_SOURCES = [src(1, ERASMUS, "p.345"), src(4, TKIT6, "p.17"), src(8, TKIT6, "p.131")]
Q035_TEXT = "### **3. Inclusive Group Dynamics (T-KIT 6, p.130)**  \nText.\n"


class Fake:
    """Stands in for llm_providers.TextStream."""

    def __init__(self, chunks):
        self.chunks, self.meta = chunks, {}

    def __iter__(self):
        yield from self.chunks


def streamed(text, sources, seed):
    rnd, chunks, i = random.Random(seed), [], 0
    while i < len(text):
        k = rnd.randint(1, 12)
        chunks.append(text[i:i + k])
        i += k
    s = cg.GuardedStream(Fake(chunks), sources)
    return "".join(s), s.meta


class KeepsBackedReferences(unittest.TestCase):
    def test_q055_pages_inside_retrieved_sections_are_kept(self):
        self.assertEqual(cg.clean_text(Q055_TEXT, Q055_SOURCES), (Q055_TEXT, []))

    def test_q056_ranges_with_spaces_and_en_dashes_are_kept(self):
        self.assertEqual(cg.clean_text(Q056_TEXT, Q056_SOURCES), (Q056_TEXT, []))

    def test_q068_ranges_across_two_sections_are_kept(self):
        # pp.343-345 is covered by three one-page sections together
        self.assertEqual(cg.clean_text(Q068_TEXT, Q068_SOURCES), (Q068_TEXT, []))

    def test_q009_and_q014_without_page_numbers_are_unchanged(self):
        for text in (Q009_TEXT, Q014_TEXT):
            self.assertEqual(cg.clean_text(text, Q055_SOURCES), (text, []))

    def test_no_sources_means_no_change(self):
        self.assertEqual(cg.clean_text(Q040_TEXT, []), (Q040_TEXT, []))
        self.assertEqual(cg.clean_text(Q040_TEXT, [src(1, TKIT4, "")]), (Q040_TEXT, []))


class RemovesUnbackedReferences(unittest.TestCase):
    def test_q040_removes_reference_inside_brackets(self):
        new, removed = cg.clean_text(Q040_TEXT, Q040_SOURCES)
        self.assertEqual(removed, ["p.86", "p.135"])
        self.assertIn('attitude (*T-Kit 4*).', new)
        self.assertIn("(from *ALL DIFFERENT ALL EQUAL*) to highlight", new)

    def test_q069_removes_a_bracket_holding_only_the_page(self):
        new, removed = cg.clean_text(Q069_TEXT, Q069_SOURCES)
        self.assertEqual(removed, ["p.4"])
        self.assertEqual(new, "**Source:** *100 Ways to Energise Groups*  \nNext game.\n")

    def test_q070_removes_ranges_outside_the_sources(self):
        new, removed = cg.clean_text(Q070_TEXT, Q070_SOURCES)
        self.assertEqual(removed, ["pp.94–95", "p.93–100"])
        self.assertIn("(from **T-KIT 8**)", new)
        self.assertIn("**European Solidarity Corps Guide** as a structure", new)

    def test_q035_off_by_one_page_is_removed(self):
        new, removed = cg.clean_text(Q035_TEXT, Q035_SOURCES)
        self.assertEqual(removed, ["p.130"])
        self.assertIn("(T-KIT 6)", new)

    def test_range_partly_outside_is_removed(self):
        sources = [src(1, ERASMUS, "p.155"), src(2, ERASMUS, "pp.157-158")]
        new, removed = cg.clean_text("See the Guide, pp.155–157, for details.", sources)
        self.assertEqual((new, removed), ("See the Guide for details.", ["pp.155–157"]))

    def test_page_of_another_document_is_removed(self):
        # p.156 was retrieved, but from the Erasmus+ Guide, not from T-Kit 6
        sources = [src(1, ERASMUS, "p.156"), src(2, TKIT6, "pp.12-14")]
        new, removed = cg.clean_text("Reassess the goals (T-Kit 6, p.156).", sources)
        self.assertEqual((new, removed), ("Reassess the goals (T-Kit 6).", ["p.156"]))
        # the same page with the right document, or with none named, stays
        self.assertEqual(cg.clean_text("As the Erasmus+ Guide says (p.156).", sources)[1], [])
        self.assertEqual(cg.clean_text("As the guide says (p.156).", sources)[1], [])

    def test_lower_case_words_do_not_name_a_document(self):
        # "inclusive" is in a source title, but here it is an ordinary word
        sources = [src(1, ERASMUS, "p.155"), src(2, "Salto-Handbook for Inclusive Youth Projects", "p.47")]
        text = "- **Accessible and inclusive design**: The Guide (2026, p.155) says so."
        self.assertEqual(cg.clean_text(text, sources), (text, []))

    def test_other_languages(self):
        sources = [src(1, ERASMUS, "pp.10-12")]
        cases = {
            "Véase la Guía (pág. 40).": ("Véase la Guía.", ["pág. 40"]),
            "Δείτε τον Οδηγό (σελ. 40).": ("Δείτε τον Οδηγό.", ["σελ. 40"]),
            "Видете го Водичот (стр. 40).": ("Видете го Водичот.", ["стр. 40"]),
            "Véase la Guía (págs. 10-12).": ("Véase la Guía (págs. 10-12).", []),
            "Δείτε τον Οδηγό, σελ. 11.": ("Δείτε τον Οδηγό, σελ. 11.", []),
        }
        for text, want in cases.items():
            self.assertEqual(cg.clean_text(text, sources), want, text)

    def test_words_that_only_look_like_references_are_kept(self):
        sources = [src(1, ERASMUS, "p.1")]
        text = "Use step 3, app.5 settings and 20 p.m. sessions; group 12 is fine."
        self.assertEqual(cg.clean_text(text, sources), (text, []))


class Streaming(unittest.TestCase):
    CASES = [(Q055_TEXT, Q055_SOURCES), (Q056_TEXT, Q056_SOURCES), (Q068_TEXT, Q068_SOURCES),
             (Q040_TEXT, Q040_SOURCES), (Q069_TEXT, Q069_SOURCES), (Q070_TEXT, Q070_SOURCES),
             (Q035_TEXT, Q035_SOURCES)]

    def test_any_chunking_gives_the_same_text_as_the_whole_answer(self):
        for text, sources in self.CASES:
            want, removed = cg.clean_text(text, sources)
            for seed in range(40):
                got, meta = streamed(text, sources, seed)
                self.assertEqual(got, want, f"seed {seed}")
                self.assertEqual(meta["pages_removed"], len(removed))

    def test_one_chunk_per_character(self):
        want, _ = cg.clean_text(Q040_TEXT, Q040_SOURCES)
        self.assertEqual("".join(cg.GuardedStream(Fake(list(Q040_TEXT)), Q040_SOURCES)), want)

    def test_without_sources_chunks_pass_straight_through(self):
        chunks = ["a (p.", "4) b"]
        self.assertEqual(list(cg.GuardedStream(Fake(chunks), [])), chunks)


if __name__ == "__main__":
    unittest.main()
