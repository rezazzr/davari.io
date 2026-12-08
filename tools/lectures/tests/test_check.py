"""The fidelity check applies the corrections a page records, in order, before comparing."""

from lecture_tools.check import compare

DECK = {
    "frames": [
        {
            "number": 4,
            "sections": [],
            "skip": False,
            "title": "Functions",
            "text": "Defenition\nDecreasing: f is increasing if x < y.\nStrictly Decreasing: f is increasing if x < y.",
        }
    ]
}

PAGE = """### Functions

:::block[Definition]
- **Decreasing**: $f$ is decreasing if $x < y$.
- **Strictly Decreasing**: $f$ is strictly decreasing if $x < y$.
:::
"""


def page_with(*corrections: str) -> str:
    listed = "".join(f"  - '{c}'\n" for c in corrections)
    return f"---\ncorrections:\n{listed}---\n{PAGE}" if corrections else PAGE


def test_unrecorded_corrections_show_up_as_missing_words():
    report = compare(DECK, page_with())
    assert not report.ok
    assert report.missing == {"defenition": 1, "increasing": 2}


def test_recorded_corrections_apply_in_order_and_pass():
    report = compare(DECK, page_with(
        "Defenition → Definition",
        "Strictly Decreasing: f is increasing → Strictly Decreasing: f is strictly decreasing",
        "Decreasing: f is increasing → Decreasing: f is decreasing",
    ))
    assert report.ok, (report.missing, report.unused)


def test_corrections_may_quote_the_page_markup():
    report = compare(DECK, page_with(
        "Defenition → Definition",
        r"**Strictly Decreasing**: $f$ is increasing → **Strictly Decreasing**: $f$ is strictly decreasing",
        r"Decreasing: f is increasing if x < y → Decreasing: $f$ is decreasing if $x \lt y$",
    ))
    assert report.ok, (report.missing, report.unused)


def test_a_correction_that_matches_nothing_is_reported():
    report = compare(DECK, page_with(
        "Defenition → Definition",
        "Strictly Decreasing: f is increasing → Strictly Decreasing: f is strictly decreasing",
        "Decreasing: f is increasing → Decreasing: f is decreasing",
        "Definiton → Definition",
    ))
    assert not report.ok
    assert report.unused == ["Definiton → Definition"]


def test_in_page_links_and_card_anchors_add_no_words():
    deck = {"frames": [{"number": 2, "sections": [], "skip": False, "title": "Relations",
                        "text": "Example\nWhich of the relations on slide 5 are reflexive?"}]}
    page = """---
corrections:
  - 'on slide 5 → in the first example'
---
:::problem[Example]{#relations}
Which of the relations [in the first example](#relations) are reflexive?
:::
"""
    report = compare(deck, page)
    assert report.ok and not report.extra, (report.missing, report.extra, report.unused)
