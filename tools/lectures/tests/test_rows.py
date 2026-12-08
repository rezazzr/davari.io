"""Focused checks for rebuilding mathematics from positioned glyphs."""

from lecture_tools.frames import Context, Region, code_units
from lecture_tools.pdfpage import Glyph, Rule, Slide, _merge_negations
from lecture_tools.rows import build_rows, inline_markdown

FONTS = {"rm": "CMSS10", "it": "CMSSI10", "mi": "CMMI10", "sy": "CMSY10", "tt": "CMTT9"}


def glyphs(*specs):
    """Each spec is (char, role, x0, base, size); widths follow a simple monospace guess."""
    out = []
    for uid, (c, role, x0, base, size) in enumerate(specs):
        width = 0.5 * size
        out.append(Glyph(c=c, font=FONTS[role], role=role, size=size, color=0, x0=x0, x1=x0 + width,
                         top=base - 0.78 * size, bottom=base + 0.22 * size, base=base, uid=uid))
    return out


def markdown(items, rules=()):
    rows = build_rows(items, list(rules))
    return [inline_markdown(row.items) for row in rows]


def test_rule_over_glyphs_becomes_a_complement():
    # \overline{A \cup B} = C, with the bar drawn above A ∪ B only.
    items = glyphs(("A", "it", 10, 100, 10.9), ("∪", "sy", 18, 100, 10.9), ("B", "it", 27, 100, 10.9),
                   ("=", "rm", 40, 100, 10.9), ("C", "it", 50, 100, 10.9))
    bar = Rule(10, 90.6, 32.5, 91.0)
    assert markdown(items, [bar]) == [r"$\overline{A \cup B} = C$"]


def test_numerator_and_denominator_around_a_short_rule_become_a_fraction():
    items = glyphs(("f", "it", 10, 100, 10.9), ("=", "rm", 20, 100, 10.9),
                   ("1", "rm", 30, 95.8, 7.97), ("x", "it", 30, 103.8, 7.97))
    bar = Rule(29.5, 97.2, 34.5, 97.6)
    assert markdown(items, [bar]) == [r"$f = \frac{1}{x}$"]


def test_raised_smaller_glyph_after_a_base_is_a_superscript():
    items = glyphs(("x", "it", 10, 100, 10.9), ("2", "rm", 15.6, 96.0, 7.97), ("+", "rm", 22, 100, 10.9),
                   ("1", "rm", 30, 100, 10.9))
    assert markdown(items) == ["$x^2 + 1$"]


def test_not_slash_folds_into_the_following_relation():
    items = glyphs(("x", "it", 10, 100, 10.9), ("\u0338", "sy", 20, 100, 10.9), ("=", "rm", 20.2, 100, 10.9),
                   ("y", "it", 30, 100, 10.9))
    merged = _merge_negations(items)
    assert [g.c for g in merged] == ["x", "≠", "y"]
    assert markdown(merged) == [r"$x \neq y$"]


def test_quotes_and_trailing_punctuation_stay_outside_formulas():
    items = glyphs(("“", "rm", 10, 100, 10.9), ("x", "it", 15, 100, 10.9), ("=", "rm", 23, 100, 10.9),
                   ("1", "rm", 32, 100, 10.9), (",", "rm", 37.5, 100, 10.9), ("”", "rm", 41, 100, 10.9))
    assert markdown(items) == ["“$x = 1$,”"]


def test_listing_spacing_follows_each_line_advance():
    # Flexible columns: the first line advances 5.5pt per character, the second 4.7pt.
    line_one = [(c, "tt", 10 + 5.5 * k, 100, 9.0) for k, c in enumerate("a = 3") if c != " "]
    line_two = [(c, "tt", 10 + 4.7 * k, 111, 9.0) for k, c in enumerate("4 is ok") if c != " "]
    slide = Slide(index=0, label="1", width=362.8, height=272.1, title="")
    context = Context(slide, {}, {}, {}, "python")
    unit = code_units(glyphs(*line_one, *line_two), Region(5, 90, 300, 120), context)
    assert [line["text"] for line in unit["lines"]] == ["a = 3", "4 is ok"]


def test_script_of_a_script_follows_its_base():
    # 0^{2^n}: the n sits on the 2, which sits on the 0.
    items = glyphs(("0", "rm", 10, 100, 10.9), ("2", "rm", 15.4, 95.5, 7.97), ("n", "it", 19.7, 92.7, 5.98))
    assert markdown(items) == ["$0^{2^n}$"]


def test_glyphs_centred_over_and_under_a_large_operator_become_its_limits():
    items = glyphs(("∞", "sy", 22.0, 86.0, 7.97), ("n", "it", 18.5, 112.0, 7.97), ("=", "rm", 22.6, 112.0, 7.97),
                   ("1", "rm", 26.7, 112.0, 7.97), ("R", "it", 40, 100, 10.9))
    operator = Glyph(c="⋃", font="CMEX10", role="ex", size=10.9, color=0, x0=20, x1=32, top=89, bottom=100,
                     base=89.6, uid=len(items))
    assert markdown(items + [operator]) == [r"$\bigcup_{n=1}^{\infty} R$"]


def test_accent_glyph_above_a_letter_becomes_an_accent():
    hat = Glyph(c="ˆ", font="CMSS10", role="rm", size=10.9, color=0, x0=10.4, x1=15.9, top=88.5, bottom=99.6, base=97.3)
    items = glyphs(("δ", "mi", 10, 100, 10.9))
    hat.uid = len(items)
    assert markdown(items + [hat]) == [r"$\hat{\delta}$"]


def test_underlined_words_inside_a_sentence_are_not_a_fraction():
    # "see Binary files here" with an underline under the link and the next line below it.
    words = [(c, "rm", 10 + 5.4 * k, 100, 10.9) for k, c in enumerate("see Binary files here") if c != " "]
    below = [(c, "rm", 10 + 5.4 * k, 113.6, 10.9) for k, c in enumerate("next line text") if c != " "]
    underline = Rule(31.6, 101.6, 96.4, 102.0)
    rows = markdown(glyphs(*words, *below), [underline])
    assert rows == ["see Binary files here", "next line text"]
