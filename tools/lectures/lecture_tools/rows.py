"""Rebuild lines of text and mathematics from positioned glyphs.

Beamer slides are typeset by TeX, so the PDF keeps the exact glyph positions,
fonts and rules. Fonts tell math from prose, rules recover overlines, fraction
bars and radicals, and baseline offsets recover superscripts and subscripts.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Iterator

from .pdfpage import Glyph, Link, Rule

MATH_ROLES = {"mi", "sy", "ex", "bb", "am", "frak"}
PUNCT = set(",.;:!?")
QUOTES = set("'’‘“”\"")
OPERATOR_NAMES = {
    "log", "ln", "exp", "sin", "cos", "tan", "max", "min", "gcd", "lcm", "deg",
    "det", "dim", "lim", "sup", "inf", "mod", "arg", "ker", "Pr",
}

SYMBOLS = {
    "∪": r"\cup", "∩": r"\cap", "→": r"\to", "←": r"\leftarrow", "↔": r"\leftrightarrow",
    "⇒": r"\Rightarrow", "⇐": r"\Leftarrow", "⇔": r"\Leftrightarrow", "⟶": r"\longrightarrow",
    "⟹": r"\implies", "⟺": r"\iff", "↦": r"\mapsto", "↑": r"\uparrow", "↓": r"\downarrow",
    "≤": r"\le", "≥": r"\ge", "≠": r"\neq", "∈": r"\in", "∉": r"\notin", "∋": r"\ni",
    "⊆": r"\subseteq", "⊂": r"\subset", "⊇": r"\supseteq", "⊃": r"\supset", "⊊": r"\subsetneq",
    "⊈": r"\nsubseteq", "¬": r"\neg", "∧": r"\land", "∨": r"\lor", "∀": r"\forall",
    "∃": r"\exists", "∄": r"\nexists", "∅": r"\emptyset", "×": r"\times", "·": r"\cdot",
    "∗": "*", "−": "-", "±": r"\pm", "∓": r"\mp", "∞": r"\infty", "≡": r"\equiv",
    "∼": r"\sim", "≈": r"\approx", "≅": r"\cong", "⊕": r"\oplus", "⊗": r"\otimes",
    "◦": r"\circ", "∘": r"\circ", "⋆": r"\star", "∣": r"\mid", "∥": r"\parallel",
    "⌊": r"\lfloor", "⌋": r"\rfloor", "⌈": r"\lceil", "⌉": r"\rceil", "⟨": r"\langle",
    "⟩": r"\rangle", "∑": r"\sum", "∏": r"\prod", "⋃": r"\bigcup", "⋂": r"\bigcap",
    "∫": r"\int", "…": r"\ldots", "⋯": r"\cdots", "⋮": r"\vdots", "′": "'", "∂": r"\partial",
    "∇": r"\nabla", "∴": r"\therefore", "∵": r"\because", "□": r"\square", "■": r"\blacksquare",
    "∖": r"\setminus", "⊢": r"\vdash", "⊨": r"\models", "⊤": r"\top", "⊥": r"\bot",
    "≺": r"\prec", "≼": r"\preceq", "⪯": r"\preceq", "≻": r"\succ", "⪰": r"\succeq",
    "⊑": r"\sqsubseteq", "÷": r"\div", "†": r"\dagger", "‡": r"\ddagger", "ℵ": r"\aleph",
    "∠": r"\angle", "△": r"\triangle", "♦": r"\diamond", "⋄": r"\diamond", "≪": r"\ll",
    "≫": r"\gg", "⊄": r"\not\subset", "≃": r"\simeq", "∝": r"\propto", "⊎": r"\uplus",
    "ϵ": r"\epsilon", "ε": r"\varepsilon", "α": r"\alpha", "β": r"\beta", "γ": r"\gamma",
    "δ": r"\delta", "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ϑ": r"\vartheta",
    "ι": r"\iota", "κ": r"\kappa", "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi",
    "π": r"\pi", "ϖ": r"\varpi", "ρ": r"\rho", "ϱ": r"\varrho", "σ": r"\sigma",
    "ς": r"\varsigma", "τ": r"\tau", "υ": r"\upsilon", "ϕ": r"\phi", "φ": r"\varphi",
    "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta",
    "Θ": r"\Theta", "Λ": r"\Lambda", "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma",
    "Υ": r"\Upsilon", "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
    "⊅": r"\not\supset", "⊉": r"\nsupseteq", "≢": r"\not\equiv", "≁": r"\nsim",
    "∤": r"\nmid", "↛": r"\nrightarrow", "↮": r"\nleftrightarrow", "≮": r"\nless", "≯": r"\ngtr",
    "≰": r"\nleq", "≱": r"\ngeq",
    "{": r"\{", "}": r"\}", "#": r"\#", "%": r"\%", "&": r"\&", "_": r"\_", "$": r"\$",
    "\\": r"\backslash", "~": r"\sim", "^": r"\hat{}", "√": r"\surd",
}

TEXT_REPLACEMENTS = {"−": "-", "∗": "*"}
BIG_OPERATORS = set("∑∏∐⋃⋂⨄⨆⋀⋁⨁⨂⨀∫∮")
ACCENTS = {"ˆ": r"\hat", "^": r"\hat", "˜": r"\tilde", "~": r"\tilde", "¯": r"\bar", "˙": r"\dot",
           "¨": r"\ddot", "´": r"\acute", "`": r"\grave", "ˇ": r"\check", "˘": r"\breve", "˚": r"\mathring"}


@dataclass
class Item:
    """A glyph, or a structure (fraction, radical, overline) built from glyphs."""

    kind: str
    x0: float
    x1: float
    glyph: Glyph | None = None
    script: str = ""
    parts: list[list["Item"]] = field(default_factory=list)
    href: str = ""
    attached: bool = False
    level: int = 0
    accent: str = ""
    # Limits of a large operator sort right after it, wherever they start.
    anchor: float | None = None

    def glyphs(self) -> Iterator[Glyph]:
        if self.glyph is not None:
            yield self.glyph
        for part in self.parts:
            for item in part:
                yield from item.glyphs()

    @property
    def size(self) -> float:
        sizes = [g.size for g in self.glyphs()]
        return max(sizes) if sizes else 10.0


@dataclass
class Row:
    items: list[Item]
    base: float
    size: float

    @property
    def x0(self) -> float:
        return min(item.x0 for item in self.items)

    @property
    def x1(self) -> float:
        return max(item.x1 for item in self.items)

    @property
    def top(self) -> float:
        return min(g.top for g in self.glyphs())

    @property
    def bottom(self) -> float:
        return max(g.bottom for g in self.glyphs())

    def glyphs(self) -> Iterator[Glyph]:
        for item in self.items:
            yield from item.glyphs()

    @property
    def text(self) -> str:
        return plain_text(self.items)


def _items(glyphs: Iterable[Glyph]) -> list[Item]:
    return [Item("g", g.x0, g.x1, glyph=g) for g in sorted(glyphs, key=lambda g: g.x0)]


def _dominant_size(glyphs: Iterable[Glyph]) -> float:
    counts = Counter(round(g.size, 1) for g in glyphs)
    return counts.most_common(1)[0][0] if counts else 10.0


def build_rows(glyphs: list[Glyph], rules: list[Rule], links: list[Link] = ()) -> list[Row]:
    """Group glyphs into rows, rebuilding radicals, fractions, overlines and scripts."""
    pool: dict[int, Glyph] = {g.uid: g for g in glyphs}
    horizontal = sorted((r for r in rules if r.horizontal), key=lambda r: r.x1 - r.x0)
    used_rules: set[int] = set()
    structures: list[tuple[float, Item]] = []

    # Accents such as the hat in \hat{\delta} are separate glyphs drawn just above their letter.
    for accent in sorted((g for g in pool.values() if g.c in ACCENTS and g.role != "tt"), key=lambda g: g.x0):
        target = min(
            (
                g for g in pool.values()
                if g is not accent and g.c not in ACCENTS and g.role != "tt" and g.x0 - 1.5 <= accent.cx <= g.x1 + 1.5
                and 0.5 <= g.base - accent.base <= 0.75 * g.size
            ),
            key=lambda g: abs(g.cx - accent.cx),
            default=None,
        )
        if target is None:
            continue
        pool.pop(accent.uid, None)
        pool.pop(target.uid, None)
        structures.append((target.base, Item(
            "accent", target.x0, target.x1, parts=[[Item("g", target.x0, target.x1, glyph=target)]],
            accent=ACCENTS[accent.c],
        )))

    # Radicals: the radical sign hangs below its baseline and its top meets the left end of the bar.
    for glyph in sorted((g for g in pool.values() if g.c == "√"), key=lambda g: g.x0):
        rule = next(
            (
                (i, r) for i, r in enumerate(horizontal)
                if i not in used_rules and abs(r.x0 - glyph.x1) < 1.5 and glyph.base - 3.5 <= r.y <= glyph.base + 1.5
            ),
            None,
        )
        if rule is None:
            continue
        index_rule, bar = rule
        body = [
            g for g in pool.values()
            if g is not glyph and bar.x0 - 0.5 <= g.cx <= bar.x1 + 0.5 and 0 < g.base - bar.y < 1.15 * g.size
        ]
        if not body:
            continue
        body_base = max(body, key=lambda g: g.size).base
        body_size = max(g.size for g in body)
        index = [
            g for g in pool.values()
            if g is not glyph and g not in body and g.x1 <= glyph.x0 + 0.75 * glyph.size
            and g.x0 >= glyph.x0 - 0.8 * glyph.size and g.base < body_base - 1.5 and g.size < 0.85 * body_size
            and glyph.base - 2.0 <= g.base <= glyph.base + 0.65 * glyph.size
        ]
        for g in (glyph, *body, *index):
            pool.pop(g.uid, None)
        used_rules.add(index_rule)
        inner = [r for j, r in enumerate(horizontal) if j not in used_rules and bar.x0 <= r.x0 and r.x1 <= bar.x1 and r.y > bar.y + 1]
        item = Item(
            "sqrt",
            min([glyph.x0, *(g.x0 for g in index)]),
            bar.x1,
            parts=[_items(index), _flatten(build_rows(body, inner))],
        )
        structures.append((body_base, item))

    # Fractions: a short rule with a numerator just above and a denominator just below.
    for i, rule in enumerate(horizontal):
        if i in used_rules or rule.length > 160:
            continue
        candidates = [g for g in pool.values() if rule.x0 - 1.0 <= g.cx <= rule.x1 + 1.0]
        numerator = [g for g in candidates if 0 < rule.y - g.base <= 0.45 * g.size + 1.0]
        denominator = [
            g for g in candidates
            if g.base > rule.y and g.top - rule.y < 0.35 * g.size + 1.0 and g.base - rule.y < 1.3 * g.size
        ]
        if not numerator or not denominator:
            continue
        # An underlined phrase, such as a link, shares its baseline with the rest of the sentence.
        taken = {g.uid for g in numerator}
        size = max(g.size for g in numerator)
        beside = [
            g for g in pool.values()
            if g.uid not in taken and abs(g.base - numerator[0].base) < 0.4 and g.size >= 0.95 * size
            and (g.x1 < rule.x0 - 0.5 or g.x0 > rule.x1 + 0.5) and min(abs(g.x1 - rule.x0), abs(g.x0 - rule.x1)) < 40
        ]
        if len(beside) >= 2:
            used_rules.add(i)
            continue
        width = max(g.x1 for g in numerator + denominator) - min(g.x0 for g in numerator + denominator)
        if width > rule.length + 2.0:
            continue
        for g in numerator + denominator:
            pool.pop(g.uid, None)
        used_rules.add(i)
        item = Item(
            "frac",
            rule.x0,
            rule.x1,
            parts=[_flatten(build_rows(numerator, [])), _flatten(build_rows(denominator, []))],
        )
        # The bar sits on the math axis, about a quarter of an em above the baseline.
        structures.append((rule.y + 2.7, item))

    # Overlines: a rule just above the glyphs it covers. Nested bars are sorted inside out.
    overlines: list[set[int]] = []
    for i, rule in enumerate(horizontal):
        if i in used_rules or rule.length > 200:
            continue
        # A rule just under a line of text underlines it: it is not a bar over the next line.
        underlined = [g for g in pool.values() if rule.x0 - 0.5 <= g.cx <= rule.x1 + 0.5 and 0 < rule.y - g.base < 0.35 * g.size]
        below = [
            g for g in pool.values()
            if rule.x0 - 0.8 <= g.cx <= rule.x1 + 0.8 and 0.4 * g.size <= g.base - rule.y <= 1.08 * g.size
        ]
        if underlined or not below:
            continue
        left, right = min(g.x0 for g in below), max(g.x1 for g in below)
        if abs(left - rule.x0) > 2.6 or abs(right - rule.x1) > 2.6:
            continue
        used_rules.add(i)
        overlines.append({g.uid for g in below})

    lines = _cluster(list(pool.values()))
    lines = _attach_scripts(lines)
    rows = [Row(items, base, size) for base, size, items in lines]
    for base, item in structures:
        row = _row_for(rows, base, item)
        if row is None:
            rows.append(Row([item], base, item.size))
        else:
            row.items.append(item)
    for row in rows:
        row.items.sort(key=lambda it: (it.anchor if it.anchor is not None else it.x0, 0 if not it.script else 1))
        for group in sorted(overlines, key=len):
            row.items = _wrap_overline(row.items, group)
    _apply_links(rows, links)
    rows.sort(key=lambda r: r.base)
    return rows


def _flatten(rows: list[Row]) -> list[Item]:
    items: list[Item] = []
    for row in sorted(rows, key=lambda r: r.base):
        items.extend(row.items)
    return items


def _cluster(glyphs: list[Glyph]) -> list[list[Glyph]]:
    lines: list[list[Glyph]] = []
    for glyph in sorted((g for g in glyphs if g.role != "ex"), key=lambda g: g.base):
        if lines and abs(glyph.base - lines[-1][-1].base) <= 0.9:
            lines[-1].append(glyph)
        else:
            lines.append([glyph])
    # Big delimiters and operators from the math extension font hang from their own baselines:
    # each joins the line it overlaps most, preferring full-size lines over scripts.
    for glyph in (g for g in glyphs if g.role == "ex"):
        scored = [
            (_overlap(glyph.top, glyph.bottom, min(g.top for g in line), max(g.bottom for g in line))
             * _dominant_size(line), k)
            for k, line in enumerate(lines)
        ]
        best = max(scored, default=(0.0, -1))
        if best[0] > 0:
            lines[best[1]].append(glyph)
        else:
            lines.append([glyph])
    return lines


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _attach_scripts(lines: list[list[Glyph]]) -> list[tuple[float, float, list[Item]]]:
    """Move smaller glyphs next to a base glyph into that base's line as scripts.

    Lines are handled from the smallest type up, so a script of a script (the n in 0^{2^n})
    first joins its own base and then follows it, one level deeper. Glyphs centred above or
    below a large operator become its limits.
    """
    info = []
    for line in lines:
        main = [g for g in line if g.role != "ex"] or line
        info.append({"base": Counter(round(g.base, 1) for g in main).most_common(1)[0][0],
                     "size": _dominant_size(main), "items": _items(line)})
    order = sorted(range(len(info)), key=lambda i: -info[i]["size"])
    for i in reversed(order):
        line = info[i]
        if not line["items"]:
            continue
        keep: list[Item] = []
        previous: Item | None = None
        moved_to: int | None = None
        for item in sorted(line["items"], key=lambda it: it.x0):
            glyph = item.glyph
            if item.script:
                # Attached earlier to a glyph of this line: it follows that glyph.
                if moved_to is not None:
                    item.level += 1
                    info[moved_to]["items"].append(item)
                else:
                    keep.append(item)
                continue
            parent = None
            limit = None
            for j in order:
                other = info[j]
                if j == i or other["size"] < glyph.size * 1.12:
                    continue
                if previous is not None and moved_to == j and glyph.x0 - previous.glyph.x1 < 1.6:
                    parent = j
                    break
                limit = next(
                    (
                        c for c in other["items"]
                        if c.kind == "g" and not c.script and c.glyph.c in BIG_OPERATORS
                        and c.x0 - 4 <= glyph.cx <= c.x1 + 4
                        and (glyph.base <= c.glyph.top + 1.5 or glyph.top >= c.glyph.bottom - 1.5)
                        and abs(glyph.base - c.glyph.base) < 2.5 * other["size"]
                    ),
                    None,
                )
                if limit is not None:
                    parent = j
                    break
                offset = glyph.base - other["base"]
                if not -0.62 * other["size"] <= offset <= 0.5 * other["size"]:
                    continue
                adjacent = any(
                    -1.0 <= glyph.x0 - candidate.x1 <= 2.4
                    for candidate in other["items"] if not candidate.script
                )
                # Footnote marks sit just before the note they introduce.
                leading = glyph.c.isalnum() and any(
                    -0.5 <= candidate.x0 - glyph.x1 <= 2.0 and candidate.x0 <= min(c.x0 for c in other["items"]) + 0.5
                    for candidate in other["items"] if not candidate.script
                )
                if adjacent or leading:
                    parent = j
                    break
            if parent is None:
                keep.append(item)
                moved_to = None
            else:
                if limit is not None:
                    item.script = "sup" if glyph.base <= limit.glyph.top + 1.5 else "sub"
                    item.anchor = limit.x0 + 0.01
                elif previous is not None and moved_to == parent and previous.script:
                    item.script, item.anchor = previous.script, previous.anchor
                else:
                    item.script = "sup" if glyph.base < info[parent]["base"] - 0.3 else "sub"
                item.level = 1
                info[parent]["items"].append(item)
                moved_to = parent
            previous = item
        line["items"] = keep
    return [(line["base"], line["size"], line["items"]) for line in info if line["items"]]


def _row_for(rows: list[Row], base: float, item: Item) -> Row | None:
    best, distance = None, 4.5
    for row in rows:
        d = abs(row.base - base)
        if d < distance:
            best, distance = row, d
    return best


def _wrap_overline(items: list[Item], group: set[int]) -> list[Item]:
    def covered(item: Item) -> bool:
        uids = [g.uid for g in item.glyphs()]
        return bool(uids) and all(uid in group for uid in uids)

    result: list[Item] = []
    run: list[Item] = []
    for item in items:
        if covered(item):
            run.append(item)
            continue
        if run:
            result.append(Item("over", run[0].x0, run[-1].x1, parts=[run]))
            run = []
        result.append(item)
    if run:
        result.append(Item("over", run[0].x0, run[-1].x1, parts=[run]))
    return result


def _apply_links(rows: list[Row], links: Iterable[Link]) -> None:
    for link in links:
        x0, y0, x1, y1 = link.rect
        for row in rows:
            for item in row.items:
                glyphs = list(item.glyphs())
                if glyphs and all(x0 - 0.5 <= g.cx <= x1 + 0.5 and y0 - 1 <= g.base <= y1 + 2 for g in glyphs):
                    item.href = link.uri


# ---------------------------------------------------------------------------
# Serialization


def plain_text(items: list[Item]) -> str:
    """Readable text with spaces around scripts and structures, for checks."""
    out = []
    previous = None
    for item in items:
        if previous is not None and (
            item.x0 - previous.x1 > 0.17 * item.size or item.script != previous.script or item.kind != "g"
        ):
            out.append(" ")
        if item.kind == "g":
            out.append(item.glyph.c)
        else:
            out.append(" ".join(plain_text(part) for part in item.parts if part))
        previous = item
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _hyphenated_suffix(items: list[Item], k: int) -> bool:
    """True at the hyphen of a compound such as ϵ-NFA, which stays outside the formula."""
    item = items[k]
    if item.kind != "g" or item.script or item.glyph.c != "-" or item.glyph.role != "rm" or k == 0 or k + 1 >= len(items):
        return False
    before, after = items[k - 1], items[k + 1]
    before_math = before.kind != "g" or before.glyph.role in MATH_ROLES or before.glyph.role == "it" or before.script
    after_text = after.kind == "g" and after.glyph.role in ("rm", "bf") and after.glyph.c.isalpha()
    return before_math and after_text


def _split_quotes(word: list[Item]) -> list[list[Item]]:
    """Typographic quotes never belong to a formula, so they become words of their own."""
    pieces: list[list[Item]] = []
    current: list[Item] = []
    for k, item in enumerate(word):
        c = item.glyph.c if item.kind == "g" else ""
        apostrophe = (
            c == "’" and 0 < k < len(word) - 1
            and word[k - 1].kind == "g" and word[k - 1].glyph.c.isalnum()
            and word[k + 1].kind == "g" and word[k + 1].glyph.c.isalpha()
        )
        if c in "“”‘’" and not apostrophe and not item.script:
            if current:
                pieces.append(current)
                current = []
            pieces.append([item])
        else:
            current.append(item)
    if current:
        pieces.append(current)
    return pieces


def split_words(items: list[Item]) -> list[list[Item]]:
    return [piece for word in _split_words(items) for piece in _split_quotes(word)]


def _split_words(items: list[Item]) -> list[list[Item]]:
    words: list[list[Item]] = []
    last_x1 = None
    last_size = 10.0
    for k, item in enumerate(items):
        if _hyphenated_suffix(items, k) and words:
            words.append([item])
            item.attached = True
        elif item.script and words:
            words[-1].append(item)
        elif last_x1 is None or item.x0 - last_x1 > max(1.3, 0.16 * max(item.size, last_size)):
            words.append([item])
        else:
            words[-1].append(item)
        last_x1 = item.x1 if last_x1 is None else max(last_x1, item.x1)
        if not item.script:
            last_size = item.size
    return words


def _is_greek(c: str) -> bool:
    return "\u0370" <= c <= "\u03ff"


def classify(word: list[Item]) -> str:
    if any(item.kind != "g" for item in word):
        return "math"
    glyphs = [item.glyph for item in word]
    roles = {g.role for g in glyphs}
    alnum_roles = {g.role for g in glyphs if g.c.isalnum()}
    if roles == {"tt"} or (alnum_roles == {"tt"} and all(g.role == "tt" or g.c in PUNCT for g in glyphs)):
        return "code"
    # Coloured upright text is a Beamer label such as "Example 1:" or "Figure:".
    if roles <= {"rm", "bf"} and all(g.colored for g in glyphs):
        return "text"
    if roles & MATH_ROLES or any(_is_greek(g.c) for g in glyphs):
        return "math"
    base = [item.glyph for item in word if not item.script]
    letters = [g for g in base if g.c.isalpha()]
    scripts = [item for item in word if item.script]
    if scripts:
        prose = len(letters) >= 2 and all(g.role in ("rm", "bf") for g in letters)
        return "text" if prose else "math"
    if any(g.role == "it" for g in letters):
        others = [g for g in base if not g.c.isalpha() and g.c not in PUNCT and g.c not in QUOTES]
        if len(letters) <= 1 or others:
            return "math"
        return "emph"
    if not letters:
        if all(g.c in QUOTES for g in base):
            return "text"
        if all(g.c in PUNCT for g in base):
            return "punct"
        if all(g.c.isdigit() or g.c in "=+-−<>()[]{}|/*∗,.:;'" for g in base):
            return "op"
    return "text"


def _promote_variables(words: list[list[Item]], labels: list[str]) -> list[str]:
    """Italic letters next to a formula, as in "xy = 01101110", are variables rather than emphasis."""
    labels = list(labels)
    # A lone italic letter beside emphasised words is part of the emphasis, as in *a ton*.
    for k, label in enumerate(labels):
        word = words[k]
        if label == "math" and len(word) == 1 and word[0].kind == "g" and word[0].glyph.role == "it":
            if (k + 1 < len(words) and labels[k + 1] == "emph") or (k > 0 and labels[k - 1] == "emph"):
                labels[k] = "emph"
    for k, label in enumerate(labels):
        if label != "emph":
            continue
        neighbours = []
        if k > 0 and not _large_gap(words[k - 1], words[k]):
            neighbours.append(k - 1)
        if k + 1 < len(words) and not _large_gap(words[k], words[k + 1]):
            neighbours.append(k + 1)
        if any(labels[n] == "math" or (labels[n] == "op" and _has_operator(words[n])) for n in neighbours):
            labels[k] = "math"
    return labels


@dataclass
class Run:
    kind: str  # "math", "text", "emph", "code", "punct", "op"
    words: list[list[Item]]


def _runs(words: list[list[Item]], labels: list[str], math_context: bool) -> list[Run]:
    runs: list[Run] = []
    i = 0
    n = len(words)
    while i < n:
        if labels[i] in ("math", "op", "punct"):
            j = i
            while j + 1 < n and labels[j + 1] in ("math", "op", "punct") and not _large_gap(words[j], words[j + 1]):
                j += 1
            group = list(range(i, j + 1))
            # A lone relation such as "= 2", revealed on a later overlay, still belongs to the formula.
            at_edge = i == 0 or j == n - 1
            has_math = any(labels[k] == "math" for k in group) or (
                math_context and at_edge and any(labels[k] == "op" and _has_operator(words[k]) for k in group)
            )
            if has_math:
                while group and labels[group[0]] == "punct":
                    runs.append(Run("text", [words[group.pop(0)]]))
                trailing = []
                while group and labels[group[-1]] == "punct":
                    trailing.insert(0, group.pop())
                if group:
                    runs.append(Run("math", [words[k] for k in group]))
                runs.extend(Run("text", [words[k]]) for k in trailing)
            else:
                runs.extend(Run("text", [words[k]]) for k in group)
            i = j + 1
        else:
            runs.append(Run(labels[i], [words[i]]))
            i += 1
    return _extend_delimiters(_split_trailing_punctuation(runs))


def _has_operator(word: list[Item]) -> bool:
    return any(g.c in "=+<>|{}*∗−-" for item in word for g in item.glyphs())


def _large_gap(left: list[Item], right: list[Item]) -> bool:
    size = max(left[-1].size, right[0].size)
    return right[0].x0 - left[-1].x1 > 1.7 * size


def _split_trailing_punctuation(runs: list[Run]) -> list[Run]:
    """Punctuation and quotation marks around a formula belong to the sentence."""
    result: list[Run] = []
    for run in runs:
        if run.kind == "math":
            first = run.words[0]
            head: list[Item] = []
            while first and first[0].kind == "g" and not first[0].script and first[0].glyph.c in "“‘\"" and first[0].glyph.role == "rm":
                head.append(first.pop(0))
            if not first:
                run.words.pop(0)
            last = run.words[-1] if run.words else []
            tail: list[Item] = []
            while last and last[-1].kind == "g" and not last[-1].script and last[-1].glyph.c in ",.;:”’\"" and last[-1].glyph.role == "rm":
                tail.insert(0, last.pop())
            if run.words and not last:
                run.words.pop()
            if head:
                result.append(Run("text", [head]))
            if run.words:
                result.append(run)
            if tail:
                result.append(Run("text", [tail]))
        else:
            result.append(run)
    return result


def _balance(run: Run) -> int:
    depth = 0
    for word in run.words:
        for item in word:
            for g in item.glyphs():
                if g.c in "{(":
                    depth += 1
                elif g.c in "})":
                    depth -= 1
    return depth


def _extend_delimiters(runs: list[Run]) -> list[Run]:
    """Keep set-builder text such as {a^n b^n | n is a multiple of 5} inside one formula."""
    result: list[Run] = []
    i = 0
    while i < len(runs):
        run = runs[i]
        if run.kind == "math" and _balance(run) > 0:
            depth = _balance(run)
            j = i + 1
            merged = [run]
            while j < len(runs) and depth > 0 and runs[j].kind in ("text", "emph", "math", "punct", "op"):
                merged.append(runs[j])
                depth += _balance(runs[j])
                j += 1
            if depth <= 0 and any(r.kind == "math" for r in merged[1:]):
                words: list[list[Item]] = []
                for part in merged:
                    if part.kind in ("text", "emph"):
                        words.extend([Item("text", w[0].x0, w[-1].x1, parts=[w])] for w in part.words)
                    else:
                        words.extend(part.words)
                result.append(Run("math", words))
                i = j
                continue
        result.append(run)
        i += 1
    return result


def _escape_text(text: str, table: bool = False) -> str:
    text = text.replace("\\", "\\\\")
    for ch in "`*_[]<>$~":
        text = text.replace(ch, "\\" + ch)
    if table:
        text = text.replace("|", "\\|")
    return text


def _glyph_text(item: Item, code: bool = False) -> str:
    c = item.glyph.c
    if code:
        return {"’": "'", "‘": "'", "”": '"', "“": '"', "−": "-", "∗": "*"}.get(c, c)
    return TEXT_REPLACEMENTS.get(c, c)


def _word_text(word: list[Item], table: bool) -> str:
    out = ""
    for item in word:
        if item.kind == "text":
            out += _word_text(item.parts[0], table)
            continue
        if item.kind != "g":
            out += plain_text([item])
            continue
        piece = _escape_text(_glyph_text(item), table)
        out += f"<sup>{piece}</sup>" if item.script == "sup" else (f"<sub>{piece}</sub>" if item.script == "sub" else piece)
    return out


def _glyph_style(glyph: Glyph) -> str:
    return "**" if glyph.role == "bf" or glyph.colored else ""


def _style_pieces(word: list[Item]) -> list[tuple[str, list[Item]]]:
    """Split a word where its weight changes, as in exists**at least one**."""
    styles: list[str | None] = []
    for item in word:
        letters = [g for g in item.glyphs() if g.c.isalnum()]
        styles.append(None if item.script or not letters else ("**" if all(_glyph_style(g) for g in letters) else ""))
    for k, item in enumerate(word):
        if styles[k] is not None:
            continue
        before = next((styles[j] for j in range(k - 1, -1, -1) if styles[j] is not None), None)
        after = next((styles[j] for j in range(k + 1, len(word)) if styles[j] is not None), None)
        # Scripts follow their base; punctuation stays outside a bold span unless enclosed by it.
        styles[k] = (before or "") if item.script else (before if before == after and before is not None else "")
    pieces: list[tuple[str, list[Item]]] = []
    for style, item in zip(styles, word):
        if pieces and pieces[-1][0] == style:
            pieces[-1][1].append(item)
        else:
            pieces.append((style or "", [item]))
    return pieces


def _latex_glyph(glyph: Glyph) -> str:
    c = glyph.c
    if glyph.role == "bb" and c.isalpha():
        return rf"\mathbb{{{c}}}"
    if glyph.role == "frak" and c.isalpha():
        return rf"\mathfrak{{{c}}}"
    if glyph.role == "bf" and c.isalpha():
        return rf"\mathbf{{{c}}}"
    if glyph.role == "sy" and c.isascii() and c.isupper():
        return rf"\mathcal{{{c}}}"
    if glyph.role == "tt":
        return rf"\texttt{{{_latex_text(c)}}}"
    if c in SYMBOLS:
        return SYMBOLS[c]
    return c


def _latex_text(text: str) -> str:
    out = ""
    for c in text:
        if c in "{}#%&_$":
            out += "\\" + c
        elif c == "\\":
            out += r"\textbackslash{}"
        elif c in "’‘":
            out += "'"
        else:
            out += c
    return out


def _group(tex: str) -> str:
    return tex if len(tex) == 1 else "{" + tex + "}"


def latex(items: list[Item]) -> str:
    """Serialize a list of items as LaTeX math."""
    tokens: list[tuple[str, float, float]] = []
    i = 0
    while i < len(items):
        item = items[i]
        if item.script:
            base = "{}"
            j = i
        else:
            base = _latex_atom(items, i)
            j = i + 1
            if item.kind == "g" and item.glyph.role == "rm" and item.glyph.c.isascii() and item.glyph.c.isalpha():
                # Collect upright letters into a word: operator names or \text.
                letters = [item]
                while j < len(items) and items[j].kind == "g" and not items[j].script and items[j].glyph.role == "rm" \
                        and items[j].glyph.c.isascii() and items[j].glyph.c.isalpha() and items[j].x0 - items[j - 1].x1 < 0.6:
                    letters.append(items[j])
                    j += 1
                word = "".join(it.glyph.c for it in letters)
                if word in OPERATOR_NAMES:
                    base = "\\" + word if word != "mod" else r"\bmod"
                elif len(word) == 1:
                    base = rf"\mathrm{{{word}}}"
                else:
                    base = rf"\text{{{_latex_text(word)}}}"
        subs, sups = [], []
        group = None
        while j < len(items) and items[j].script:
            # A deeper script belongs to the script before it, as in 0^{2^n}.
            if items[j].level <= 1 or group is None:
                group = sups if items[j].script == "sup" else subs
            group.append(items[j])
            j += 1
        tex = base
        if subs:
            tex += "_" + _group(latex([_unscript(s) for s in subs]))
        if sups:
            sup = latex([_unscript(s) for s in sups])
            tex += "^" + (r"\prime" if sup == "'" else _group(sup))
        x1 = max(it.x1 for it in items[i:j]) if j > i else item.x1
        tokens.append((tex, item.x0, x1))
        i = max(j, i + 1)
    out = ""
    previous_end = None
    for tex, x0, x1 in tokens:
        if out:
            gap = x0 - previous_end
            after_command = re.search(r"\\[A-Za-z]+$", out) and re.match(r"[A-Za-z0-9]", tex)
            # a^n b^n rather than a^nb^n, which reads as one token in the source.
            after_script = re.search(r"[\^_](\{[^{}]*\}|[A-Za-z0-9])$", out) and re.match(r"[A-Za-z0-9\\]", tex)
            if gap > 1.2 or after_command or after_script:
                out += " "
        out += tex
        previous_end = x1
    return out.strip()


def _unscript(item: Item) -> Item:
    if item.level > 1:
        return Item(item.kind, item.x0, item.x1, glyph=item.glyph, script=item.script, parts=item.parts,
                    href=item.href, level=item.level - 1, accent=item.accent)
    return Item(item.kind, item.x0, item.x1, glyph=item.glyph, parts=item.parts, href=item.href, accent=item.accent)


def _latex_atom(items: list[Item], i: int) -> str:
    item = items[i]
    if item.kind == "g":
        return _latex_glyph(item.glyph)
    if item.kind == "frac":
        return rf"\frac{{{latex(item.parts[0])}}}{{{latex(item.parts[1])}}}"
    if item.kind == "sqrt":
        index, body = item.parts
        return (rf"\sqrt[{latex(index)}]{{{latex(body)}}}" if index else rf"\sqrt{{{latex(body)}}}")
    if item.kind == "over":
        return rf"\overline{{{latex(item.parts[0])}}}"
    if item.kind == "accent":
        return rf"{item.accent}{{{latex(item.parts[0])}}}"
    if item.kind == "text":
        words = item.parts[0]
        return rf"\text{{{_latex_text(''.join(g.c for w in words for g in w.glyphs()))}}}"
    return ""


def _math_run(run: Run, table: bool) -> str:
    pieces: list[str] = []
    text_buffer: list[str] = []
    for word in run.words:
        if len(word) == 1 and word[0].kind == "text":
            text_buffer.append("".join(g.c for g in word[0].glyphs()))
            continue
        if text_buffer:
            pieces.append(rf"\text{{ {_latex_text(' '.join(text_buffer))} }}")
            text_buffer = []
        pieces.append(latex(word))
    if text_buffer:
        pieces.append(rf"\text{{ {_latex_text(' '.join(text_buffer))} }}")
    tex = " ".join(p for p in pieces if p)
    tex = re.sub(r"\.\s*\.\s*\.", r"\\ldots", tex)
    if table:
        tex = tex.replace("|", r"\vert ")
    return tex


def math_item_ids(items: list[Item]) -> set[int]:
    """Items that belong to formulas when the whole line is read at once."""
    words = split_words(items)
    labels = _promote_variables(words, [classify(word) for word in words])
    return {id(item) for word, label in zip(words, labels) if label == "math" for item in word}


def inline_markdown(
    items: list[Item], table: bool = False, math_context: bool | None = None, math_ids: set[int] | None = None
) -> str:
    """Serialize items as inline Markdown with $...$ math, **bold**, *emphasis* and `code`."""
    words = split_words(items)
    if not words:
        return ""
    labels = [classify(word) for word in words]
    if math_ids:
        labels = ["math" if any(id(item) in math_ids for item in word) else label for word, label in zip(words, labels)]
    if math_context is None:
        math_context = "math" in labels
    labels = _promote_variables(words, labels)
    runs = _runs(words, labels, math_context)
    # Each token is (style, text, href, attached to the previous token).
    tokens: list[tuple[str, str, str, bool]] = []
    for run in runs:
        href = next((item.href for word in run.words for item in word if item.href), "")
        if run.kind == "math":
            tokens.append(("$", _math_run(run, table), href, False))
        elif run.kind == "code":
            for word in run.words:
                tail = []
                while word and word[-1].kind == "g" and word[-1].glyph.role != "tt" and word[-1].glyph.c in PUNCT:
                    tail.insert(0, word.pop())
                code = "".join(_glyph_text(item, code=True) for item in word if item.kind == "g")
                tokens.append(("`", code.replace("`", "'"), href, False))
                if tail:
                    tokens.append(("", _word_text(tail, table), href, True))
        elif run.kind == "emph":
            for word in run.words:
                tokens.append(("*", _word_text(word, table), href, False))
        else:
            for word in run.words:
                for k, (style, piece) in enumerate(_style_pieces(word)):
                    word_href = next((item.href for item in piece if item.href), href)
                    tokens.append((style, _word_text(piece, table), word_href, k > 0 or piece[0].attached))
    parts: list[str] = []
    k = 0
    while k < len(tokens):
        style, text, href, attached = tokens[k]
        texts = [text]
        j = k + 1
        if style != "$":
            while j < len(tokens) and tokens[j][0] == style and tokens[j][2] == href:
                texts.append(("" if tokens[j][3] else " ") + tokens[j][1])
                j += 1
        body = "".join(texts)
        if style == "$":
            body = f"${body}$"
        elif style == "`":
            body = f"`{body}`"
        elif style:
            body = f"{style}{body}{style}"
        if href:
            body = f"[{body}]({href})"
        parts.append(("" if attached and parts else " ") + body)
        k = j
    text = "".join(parts)
    text = re.sub(r" ([,.;:!?)”’])", r"\1", text)
    text = re.sub(r"([(“‘]) ", r"\1", text)
    return text.strip()


def split_by_step(items: list[Item], step_of: dict[int, int]) -> list[tuple[int, list[Item]]]:
    """Split a row where later overlays add more glyphs to the same line."""
    groups: list[tuple[int, list[Item]]] = []
    for item in items:
        steps = [step_of.get(g.uid, 1) for g in item.glyphs()]
        step = min(steps) if steps else 1
        if item.script and groups:
            groups[-1][1].append(item)
            continue
        if groups and groups[-1][0] == step:
            groups[-1][1].append(item)
        else:
            groups.append((step, [item]))
    return groups
