"""Turn one Beamer frame (all of its overlay pages) into structured content units."""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from .pdfpage import Fill, Glyph, PlacedImage, Rule, Slide
from .rows import Item, Row, build_rows, classify, inline_markdown, latex, math_item_ids, split_by_step, split_words

SKIPPED_TITLES = {"outline", "contents of the section", "contents", "table of contents"}
EQUATION_NUMBER = re.compile(r"^\(\d+\)$")
RELATIONS = {r"\to", "=", r"\Rightarrow", r"\equiv", r"\leftrightarrow", r"\Leftrightarrow", r"\le", r"\ge",
             r"\subseteq", r"\iff", r"\implies", r"\mapsto", r"\longrightarrow", "<", ">"}


@dataclass
class Region:
    x0: float
    y0: float
    x1: float
    y1: float
    # Listings: the background bar of every line, including blank ones.
    slots: list[tuple[float, float]] | None = None

    def contains(self, x: float, y: float, pad: float = 0.5) -> bool:
        return self.x0 - pad <= x <= self.x1 + pad and self.y0 - pad <= y <= self.y1 + pad

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Block:
    title: list[Glyph]
    title_region: Region | None
    body: Region


# ---------------------------------------------------------------------------
# Overlay steps


def glyph_steps(slides: list[Slide]) -> dict[int, int]:
    """Map each glyph on the last overlay to the overlay (1-based) where it first appears."""
    final = slides[-1]
    if len(slides) == 1:
        return {g.uid: 1 for g in final.glyphs}

    def index(slide: Slide) -> dict[str, list[tuple[float, float]]]:
        table: dict[str, list[tuple[float, float]]] = {}
        for g in slide.glyphs:
            table.setdefault(g.c, []).append((g.x0, g.base))
        return table

    def present(table, glyph: Glyph) -> bool:
        return any(abs(x - glyph.x0) < 0.35 and abs(y - glyph.base) < 0.35 for x, y in table.get(glyph.c, ()))

    tables = [index(slide) for slide in slides]
    stable = all(
        sum(present(tables[-1], g) for g in slide.glyphs) >= 0.85 * len(slide.glyphs)
        for slide in slides[:-1] if slide.glyphs
    )
    steps: dict[int, int] = {}
    if stable:
        for g in final.glyphs:
            steps[g.uid] = next((k + 1 for k, table in enumerate(tables) if present(table, g)), len(slides))
        return steps
    # The layout moved between overlays (for example \only): fall back to matching whole lines.
    seen: list[dict[str, int]] = []
    for slide in slides:
        counts: dict[str, int] = {}
        for row in build_rows(slide.glyphs, slide.rules):
            counts[row.text] = counts.get(row.text, 0) + 1
        seen.append(counts)
    occurrences: dict[str, int] = {}
    for row in build_rows(final.glyphs, final.rules):
        occurrences[row.text] = occurrences.get(row.text, 0) + 1
        n = occurrences[row.text]
        step = next((k + 1 for k, counts in enumerate(seen) if counts.get(row.text, 0) >= n), len(slides))
        for g in row.glyphs():
            steps[g.uid] = step
    return steps


def image_steps(slides: list[Slide]) -> dict[int, int]:
    steps: dict[int, int] = {}
    for k, slide in enumerate(slides, start=1):
        for image in slide.images:
            steps.setdefault(image.xref, k)
    return steps


# ---------------------------------------------------------------------------
# Containers


def _lightness(fill: Fill) -> float:
    return sum(fill.color) / 3


def _neutral(fill: Fill) -> bool:
    r, g, b = fill.color
    return max(r, g, b) - min(r, g, b) < 0.012


def find_blocks(slide: Slide) -> list[Block]:
    glyphs = slide.glyphs
    titles = []
    for fill in slide.fills:
        x0, y0, x1, y1 = fill.rect
        if _lightness(fill) > 0.6 or not (9 <= y1 - y0 <= 24) or x1 - x0 < 60:
            continue
        inside = [g for g in glyphs if g.white and x0 <= g.cx <= x1 and y0 <= g.base <= y1 + 1]
        if inside:
            titles.append((Region(x0, y0, x1, y1), inside))
    bodies = [
        fill for fill in slide.fills
        if _lightness(fill) > 0.82 and not _neutral(fill) and fill.rect[3] - fill.rect[1] > 8
    ]
    blocks: list[Block] = []
    used = set()
    for region, title in titles:
        body = next(
            (
                (i, b) for i, b in enumerate(bodies)
                if i not in used and abs(b.rect[1] - region.y1) < 5 and abs(b.rect[0] - region.x0) < 3
            ),
            None,
        )
        if body is None:
            blocks.append(Block(title, region, Region(region.x0, region.y1, region.x1, region.y1 + 2)))
            continue
        used.add(body[0])
        x0, y0, x1, y1 = body[1].rect
        blocks.append(Block(title, region, Region(x0, y0, x1, y1)))
    for i, fill in enumerate(bodies):
        if i not in used:
            x0, y0, x1, y1 = fill.rect
            blocks.append(Block([], None, Region(x0, y0, x1, y1)))
    return sorted(blocks, key=lambda b: (b.title_region or b.body).y0)


def find_listings(slide: Slide) -> list[Region]:
    bars = sorted(
        (f for f in slide.fills if _neutral(f) and 0.88 < _lightness(f) < 0.995),
        key=lambda f: (f.rect[1], f.rect[0]),
    )
    regions: list[Region] = []
    for bar in bars:
        x0, y0, x1, y1 = bar.rect
        if regions and abs(regions[-1].x0 - x0) < 1.5 and y0 - regions[-1].y1 < 1.5:
            regions[-1].y1 = max(regions[-1].y1, y1)
            regions[-1].x1 = max(regions[-1].x1, x1)
            regions[-1].slots.append((y0, y1))
        else:
            regions.append(Region(x0, y0, x1, y1, slots=[(y0, y1)]))
    return regions


@dataclass
class TableFrame:
    region: Region
    columns: list[float]
    rules: list[Rule]


def find_tables(slide: Slide) -> list[TableFrame]:
    horizontal = [r for r in slide.rules if r.horizontal and r.length > 25]
    vertical = [r for r in slide.rules if not r.horizontal and r.length > 6]
    tables: list[TableFrame] = []
    used: set[int] = set()
    for i, rule in enumerate(horizontal):
        if i in used:
            continue
        group = [j for j, other in enumerate(horizontal) if j not in used
                 and min(rule.x1, other.x1) - max(rule.x0, other.x0) > 0.6 * min(rule.length, other.length)]
        rows = [horizontal[j] for j in group]
        x0, x1 = min(r.x0 for r in rows), max(r.x1 for r in rows)
        verticals = [v for v in vertical if x0 - 1 <= v.x <= x1 + 1 and
                     any(v.y0 - 1 <= r.y <= v.y1 + 1 for r in rows)]
        # Overlines also stack up as horizontal rules; table rules share their extent.
        same_extent = [r for r in rows if abs(r.x0 - x0) < 1.5 and abs(r.x1 - x1) < 1.5]
        if len(rows) < 2 or (not verticals and len(same_extent) < 3):
            continue
        used.update(group)
        y0 = min([r.y for r in rows] + [v.y0 for v in verticals])
        y1 = max([r.y for r in rows] + [v.y1 for v in verticals])
        columns = sorted({round(v.x, 1) for v in verticals if x0 + 2 < v.x < x1 - 2})
        tables.append(TableFrame(Region(x0, y0, x1, y1), columns, rows + verticals))
    return tables


# ---------------------------------------------------------------------------
# Units


@dataclass
class Context:
    slide: Slide
    steps: dict[int, int]
    image_steps: dict[int, int]
    figures: dict[int, str]
    code_language: str


def _segments(row: Row, ctx: Context, table: bool = False) -> list[list]:
    math_ids = math_item_ids(row.items)
    math_context = bool(math_ids)
    segments = []
    for step, items in split_by_step(row.items, ctx.steps):
        md = inline_markdown(items, table=table, math_context=math_context, math_ids=math_ids)
        if md:
            if segments and segments[-1][1] == step:
                segments[-1][0] += " " + md
            else:
                segments.append([md, step])
    return segments


def _row_step(row: Row, ctx: Context) -> int:
    steps = [ctx.steps.get(g.uid, 1) for g in row.glyphs()]
    return min(steps) if steps else 1


def _is_display(row: Row, region: Region) -> bool:
    words = split_words(row.items)
    labels = [classify(w) for w in words]
    if EQUATION_NUMBER.match(_word_plain(words[-1])) and len(words) > 1:
        labels = labels[:-1]
    if "math" not in labels:
        return False
    centered = abs((row.x0 + row.x1) / 2 - region.center) < 0.14 * region.width and row.x0 > region.x0 + 0.12 * region.width
    numbered = len(words) > 1 and EQUATION_NUMBER.match(_word_plain(words[-1])) and row.x1 > region.x1 - 22
    mostly_math = sum(1 for label in labels if label in ("text", "emph", "code")) <= 2
    return bool((centered and mostly_math) or numbered)


def _word_plain(word: list[Item]) -> str:
    return "".join(g.c for item in word for g in item.glyphs())


def _display_line(row: Row, ctx: Context) -> dict:
    words = split_words(row.items)
    tag = ""
    if len(words) > 1 and EQUATION_NUMBER.match(_word_plain(words[-1])):
        tag = _word_plain(words[-1])[1:-1]
        words = words[:-1]
    relation = _relation_position(words)
    left: list[str] = []
    right: list[str] = []
    previous = None
    for k, word in enumerate(words):
        target = left if relation is None or k < relation[0] else right
        if relation is not None and k == relation[0] and relation[1] > 0:
            # The relation sits inside this word: split the word around it.
            left.append(latex(word[: relation[1]]))
            target = right
            word = word[relation[1]:]
        # In display math, runs of italic letters such as XYX are variables, not emphasis.
        label = "math" if classify(word) == "emph" else classify(word)
        if previous is not None:
            gap = word[0].x0 - previous[-1].x1
            if gap > 1.7 * word[0].size:
                target.append(r"\quad")
            elif gap > 0.3 * word[0].size and (label == "text") != (classify(previous) == "text"):
                target.append(r"\ ")
        if label == "text":
            text = _latex_escape(_word_plain(word))
            if target and target[-1].startswith(r"\text{"):
                target[-1] = target[-1][:-1] + " " + text + "}"
            else:
                target.append(r"\text{" + text + "}")
        else:
            target.append(latex(word))
        previous = word
    return {
        "latex": " ".join(left + right),
        "left": " ".join(left),
        "right": " ".join(right),
        "tag": tag,
        "step": _row_step(row, ctx),
        "x": _relation_x(words, relation),
    }


def _latex_escape(text: str) -> str:
    return re.sub(r"([{}#%&_$])", r"\\\1", text).replace("’", "'")


def _relation_position(words: list[list[Item]]) -> tuple[int, int] | None:
    for k, word in enumerate(words):
        for j, item in enumerate(word):
            if item.kind == "g" and not item.script and latex([item]) in RELATIONS:
                return k, j
    return None


def _relation_x(words: list[list[Item]], relation: tuple[int, int] | None) -> float | None:
    if relation is None:
        return None
    return words[relation[0]][relation[1]].x0


def _item_owning(units: list[dict], row: Row, region: Region, gap: float) -> dict | None:
    """A display formula centred on an item's text column, right after it, belongs to that item."""
    item = units[-1] if units else None
    if item is None or item["type"] != "item" or gap > 3.0 * row.size:
        return None
    centre = (row.x0 + row.x1) / 2
    item_centre = (item["x0"] + region.x1) / 2
    return item if abs(centre - item_centre) < abs(centre - region.center) - 2 else None


def _starts_with_label(row: Row) -> bool:
    """Description lists print their labels, such as "Example 2:", in the structure colour."""
    first = split_words(row.items)[0]
    glyphs = [g for item in first for g in item.glyphs()]
    return bool(glyphs) and all(g.colored for g in glyphs) and all(g.role in ("rm", "bf") for g in glyphs)


def _markers(glyphs: list[Glyph]) -> tuple[list[Glyph], list[Glyph]]:
    """Separate the white digits printed on enumerate balls from the content."""
    markers = [g for g in glyphs if g.white and g.size < 7.5 and g.c.isdigit()]
    return [g for g in glyphs if g not in markers], markers


def _marker_for(row: Row, markers: list[Glyph]) -> str | None:
    digits = sorted((g for g in markers if g.x1 <= row.x0 + 0.5 and row.x0 - g.x1 < 16 and -1.5 <= row.base - g.base <= 4.0),
                    key=lambda g: g.x0)
    return "".join(g.c for g in digits) or None


def _bullet_for(row: Row, bullets) -> float | None:
    for x0, y0, x1, y1 in bullets:
        cy = (y0 + y1) / 2
        if x1 <= row.x0 + 0.5 and row.x0 - x1 < 11 and row.base - 0.8 * row.size <= cy <= row.base + 0.5:
            return x0
    return None


def rows_to_units(rows: list[Row], region: Region, ctx: Context, markers: list[Glyph]) -> list[dict]:
    units: list[dict] = []
    marker_xs: list[float] = []
    for row in rows:
        number = _marker_for(row, markers)
        bullet_x = _bullet_for(row, ctx.slide.bullets) if number is None else None
        if number is not None:
            marker_xs.append(min(g.x0 for g in markers if g.base <= row.base + 1.5 and g.x1 <= row.x0 + 0.5))
        elif bullet_x is not None:
            marker_xs.append(bullet_x)
    levels = sorted({round(x) for x in marker_xs})

    def level_of(x: float) -> int:
        return min(range(len(levels)), key=lambda i: abs(levels[i] - x)) if levels else 0

    previous_row: Row | None = None
    for row in rows:
        number = _marker_for(row, markers)
        bullet_x = _bullet_for(row, ctx.slide.bullets) if number is None else None
        current = units[-1] if units else None
        gap = row.base - previous_row.base if previous_row else 99
        footnote = row.items and row.items[0].script == "sup" and row.size < 9.5
        if footnote:
            unit = {"type": "footnote", "segments": _segments(row, ctx), "step": _row_step(row, ctx), "x0": row.x0, "y": row.base}
            units.append(unit)
        elif number is not None or bullet_x is not None:
            mx = bullet_x if bullet_x is not None else min(
                (g.x0 for g in markers if abs(g.base - row.base) < 4.5 and g.x1 <= row.x0 + 0.5), default=row.x0)
            units.append({
                "type": "item",
                "marker": "number" if number is not None else "bullet",
                "number": int(number) if number else None,
                "level": level_of(mx),
                "segments": _segments(row, ctx),
                "step": _row_step(row, ctx),
                "x0": row.x0,
                "y": row.base,
            })
        elif (
            current and current["type"] == "item" and current.get("blocks") and previous_row is not None
            and abs(row.x0 - current["x0"]) < 3.0 and gap < 2.6 * row.size and not _is_display(row, region)
        ):
            blocks = current["blocks"]
            if blocks[-1]["type"] == "paragraph" and gap < 1.75 * row.size:
                blocks[-1]["segments"] += _segments(row, ctx)
            else:
                blocks.append({"type": "paragraph", "segments": _segments(row, ctx), "step": _row_step(row, ctx),
                               "x0": row.x0, "y": row.base})
        elif (
            current and current["type"] in ("item", "paragraph", "footnote") and previous_row is not None
            and not _starts_with_label(row)
            and gap < 1.75 * row.size and (
                abs(row.x0 - current["x0"]) < 3.0 and previous_row.x1 > region.x1 - 0.3 * region.width
                # A wrapped line under a description label is indented past the label.
                or row.x0 > current["x0"] + 3.0 and previous_row.x1 > region.x1 - 0.1 * region.width
            )
        ):
            for segment in _segments(row, ctx):
                if current["segments"] and current["segments"][-1][1] == segment[1]:
                    current["segments"][-1][0] += " " + segment[0]
                else:
                    current["segments"].append(segment)
        elif _is_display(row, region):
            line = _display_line(row, ctx)
            owner = _item_owning(units, row, region, gap)
            blocks = owner.setdefault("blocks", []) if owner is not None else units
            last = blocks[-1] if blocks else None
            if last is not None and last["type"] == "display" and gap < 2.6 * row.size:
                last["lines"].append(line)
            else:
                blocks.append({"type": "display", "lines": [line], "step": line["step"], "x0": row.x0, "y": row.base})
        else:
            units.append({"type": "paragraph", "segments": _segments(row, ctx), "step": _row_step(row, ctx), "x0": row.x0, "y": row.base})
        previous_row = row
    for unit in units:
        unit["step"] = min([unit["step"], *(s[1] for s in unit.get("segments", []))])
        if unit["type"] == "display":
            unit["step"] = min(line["step"] for line in unit["lines"])
    return units


CODE_CHARS = {"’": "'", "‘": "'", "”": '"', "“": '"', "−": "-", "∗": "*", "{": "{", "}": "}"}


def code_units(glyphs: list[Glyph], region: Region, ctx: Context) -> dict:
    """Rebuild listing lines. Listings use flexible columns, so spacing is measured per line."""
    lines: dict[float, list[Glyph]] = {}
    for g in sorted(glyphs, key=lambda g: g.base):
        key = next((k for k in lines if abs(k - g.base) < 1.0), g.base)
        lines.setdefault(key, []).append(g)
    all_advances = []
    for line in lines.values():
        line.sort(key=lambda g: g.x0)
        all_advances += [b.x0 - a.x0 for a, b in zip(line, line[1:]) if 3.0 < b.x0 - a.x0 < 7.0]
    listing_advance = median(all_advances) if all_advances else 5.0
    # Indentation is measured from the listing's edge, so a listing indented as a whole keeps it.
    first = min(g.x0 for g in glyphs)
    margin = region.x0 + min(first - region.x0, 1.0) if region.slots else first
    result = []
    for base in sorted(lines):
        line = lines[base]
        advances = [b.x0 - a.x0 for a, b in zip(line, line[1:]) if 3.0 < b.x0 - a.x0 < 7.0]
        advance = median(advances) if advances else listing_advance
        text = " " * max(0, round((line[0].x0 - margin) / listing_advance))
        for k, g in enumerate(line):
            if k:
                gap = round((g.x0 - line[k - 1].x0) / advance) - 1
                text += " " * max(0, gap)
            text += CODE_CHARS.get(g.c, g.c)
        steps = [ctx.steps.get(g.uid, 1) for g in line]
        result.append({"text": text.rstrip(), "step": min(steps) if steps else 1, "base": base})
    result = _blank_lines(result, region)
    first = result[0]["text"] if result else ""
    language = "text" if first.startswith("$ ") else ctx.code_language
    return {"type": "code", "language": language, "lines": result, "step": min((l["step"] for l in result), default=1)}


def _blank_lines(lines: list[dict], region: Region) -> list[dict]:
    """Listings draw a bar for every line, so bars without text are blank lines."""
    slots = sorted(region.slots or [])
    if not slots or not lines:
        return [{"text": line["text"], "step": line["step"]} for line in lines]
    used = {min(range(len(slots)), key=lambda k: abs((slots[k][0] + slots[k][1]) / 2 - (line["base"] - 3))): line
            for line in lines}
    first, last = min(used), max(used)
    out = []
    for k in range(first, last + 1):
        if k in used:
            out.append({"text": used[k]["text"], "step": used[k]["step"]})
        else:
            following = next((used[n]["step"] for n in range(k + 1, last + 1) if n in used), 1)
            out.append({"text": "", "step": following})
    return out


def table_unit(glyphs: list[Glyph], table: TableFrame, ctx: Context) -> dict:
    edges = [table.region.x0, *table.columns, table.region.x1]
    rows = build_rows(glyphs, [])
    out_rows = []
    for row in rows:
        cells: list[list[Item]] = [[] for _ in range(len(edges) - 1)]
        for item in row.items:
            cx = (item.x0 + item.x1) / 2
            column = next((k for k in range(len(edges) - 1) if edges[k] - 1 <= cx <= edges[k + 1] + 1), len(edges) - 2)
            cells[column].append(item)
        if not table.columns:
            cells = _split_cells(row.items)
        out_rows.append({
            "cells": [inline_markdown(cell, table=True, math_context=True) for cell in cells],
            "step": _row_step(row, ctx),
        })
    width = max((len(r["cells"]) for r in out_rows), default=0)
    for r in out_rows:
        r["cells"] += [""] * (width - len(r["cells"]))
    return {"type": "table", "rows": out_rows, "step": min((r["step"] for r in out_rows), default=1)}


def _split_cells(items: list[Item]) -> list[list[Item]]:
    cells: list[list[Item]] = [[]]
    for item in items:
        if cells[-1] and item.x0 - cells[-1][-1].x1 > 2.0 * item.size:
            cells.append([])
        cells[-1].append(item)
    return cells


def figure_unit(image: PlacedImage, caption_rows: list[Row], ctx: Context) -> dict:
    caption = ""
    if caption_rows:
        items = [item for row in caption_rows for item in row.items]
        text = inline_markdown(items)
        caption = re.sub(r"^(\*\*Figure\*\*:|\*\*Figure:\*\*|Figure:)\s*", "", text)
    href = next(
        (link.uri for link in ctx.slide.links if _overlap_ratio(link.rect, image.bbox) > 0.5),
        "",
    )
    x0, y0, x1, y1 = image.bbox
    return {
        "type": "figure",
        "file": ctx.figures.get(image.xref, ""),
        "caption": caption,
        "href": href,
        "slide_width": round((x1 - x0) / ctx.slide.width, 3),
        "step": ctx.image_steps.get(image.xref, 1),
        "y0": y0,
        "x0": x0,
    }


def _overlap_ratio(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (b[2] - b[0]) * (b[3] - b[1])
    return (w * h) / area if area else 0.0


# ---------------------------------------------------------------------------
# Frames


def analyze_frame(slides: list[Slide], ctx_base: dict) -> dict:
    final = slides[-1]
    steps = glyph_steps(slides)
    ctx = Context(final, steps, image_steps(slides), ctx_base["figures"], ctx_base["code_language"])
    glyphs = list(final.glyphs)
    content: list[tuple[float, dict]] = []

    blocks = find_blocks(final)
    listings = find_listings(final)
    tables = find_tables(final)
    table_rules = {id(r) for t in tables for r in t.rules}
    free_rules = [r for r in final.rules if id(r) not in table_rules]

    def take(predicate) -> list[Glyph]:
        nonlocal glyphs
        chosen = [g for g in glyphs if predicate(g)]
        ids = {g.uid for g in chosen}
        glyphs = [g for g in glyphs if g.uid not in ids]
        return chosen

    figures_by_region: list[tuple[PlacedImage, list[Row]]] = [(image, []) for image in final.images]
    # Beamer prints "Figure: caption" directly below each captioned image.
    for image, captions in figures_by_region:
        x0, y0, x1, y1 = image.bbox
        below = [g for g in glyphs if y1 - 1 <= g.top and g.base <= y1 + 16 and x0 - 60 <= g.cx <= x1 + 60]
        rows = build_rows(below, [])
        if rows and rows[0].text.startswith("Figure"):
            captions.append(rows[0])
            ids = {g.uid for g in rows[0].glyphs()}
            glyphs = [g for g in glyphs if g.uid not in ids]

    for listing in listings:
        inside = take(lambda g, r=listing: r.contains(g.cx, g.base - 0.3 * g.size, pad=1.0))
        if inside:
            content.append((listing.y0, {"code": code_units(inside, listing, ctx), "region": listing}))

    for table in tables:
        inside = take(lambda g, t=table: t.region.contains(g.cx, g.base - 0.3 * g.size, pad=1.5))
        if inside:
            content.append((table.region.y0, {"table": table_unit(inside, table, ctx), "region": table.region}))

    block_units = []
    for block in blocks:
        title = []
        if block.title_region is not None:
            ids = {g.uid for g in block.title}
            title = [g for g in glyphs if g.uid in ids]
            glyphs = [g for g in glyphs if g.uid not in ids]
        body = take(lambda g, b=block.body: b.contains(g.cx, g.base - 0.3 * g.size, pad=0.5))
        block_units.append((block, title, body))

    def unit_list(region: Region, region_glyphs: list[Glyph]) -> list[tuple[float, dict]]:
        cleaned, markers = _markers(region_glyphs)
        rows = build_rows(cleaned, free_rules, final.links)
        return [(unit["y"], unit) for unit in rows_to_units(rows, region, ctx, markers)]

    def place_extras(region: Region | None) -> list[tuple[float, dict]]:
        extras = []
        for y, entry in content:
            r = entry["region"]
            if region is None or region.contains((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2):
                extras.append((y, entry))
        return extras

    placed_entries: set[int] = set()
    placed_images: set[int] = set()
    blocks_out = []
    for block, title, body in block_units:
        region = block.body
        units = unit_list(region, body)
        for y, entry in place_extras(region):
            placed_entries.add(id(entry))
            units.append((y, entry.get("code") or entry.get("table")))
        for k, (image, captions) in enumerate(figures_by_region):
            cx, cy = (image.bbox[0] + image.bbox[2]) / 2, (image.bbox[1] + image.bbox[3]) / 2
            if region.contains(cx, cy) and k not in placed_images:
                placed_images.add(k)
                units.append((image.bbox[1], figure_unit(image, captions, ctx)))
        units.sort(key=lambda pair: pair[0])
        title_md = inline_markdown(build_rows(title, [])[0].items) if title else ""
        unit_steps = [u["step"] for _, u in units] or [1]
        title_step = min((steps.get(g.uid, 1) for g in title), default=min(unit_steps))
        blocks_out.append((
            (block.title_region or block.body).y0,
            {"type": "block", "title": title_md, "units": [u for _, u in units], "step": min(title_step, *unit_steps)},
        ))

    free_region = Region(10.0, 0.0, final.width - 10.0, final.height)
    free_units = unit_list(free_region, glyphs)
    for y, entry in content:
        if id(entry) not in placed_entries:
            free_units.append((y, entry.get("code") or entry.get("table")))
    for k, (image, captions) in enumerate(figures_by_region):
        if k not in placed_images:
            free_units.append((image.bbox[1], figure_unit(image, captions, ctx)))
    ordered = sorted(free_units + blocks_out, key=lambda pair: pair[0])
    return {
        "title": final.title,
        "units": [unit for _, unit in ordered],
        "overlays": len(slides),
    }

