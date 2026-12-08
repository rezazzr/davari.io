"""Write lecture Markdown from an extracted deck.

The Markdown uses a few directives that the site renders as interactive pieces:

- ``:::problem[Title]`` a problem statement (default title "Problem").
- ``:::solution[Title]`` a solution that stays collapsed until the reader opens it.
- ``:::block[Title]`` any other titled Beamer block, such as a definition or a note.
- ``:::steps`` content revealed one step at a time. ``::step`` on its own line starts
  a new step at the next block, and ``:step`` starts one inside a list item, a table
  row or a line of text. Code fences take ``steps="2,4-6"``: the lines that start a step.
- ``:answer[...]`` an inline answer hidden behind a button.
- ``:::aside`` footnotes and side remarks.
- ``::figure[Caption]{src=... width=... height=... alt=... href=...}`` a slide figure.
- ``:::figures`` a row of small figures, such as logos.
"""

from __future__ import annotations

import re

from .manifest import Lecture, Manifest

SOLUTION = re.compile(r"^solution", re.I)
PROBLEM = re.compile(r"^(problem|question|example|exercise)", re.I)
COLUMN_WIDTH = 720


def _fence(body: str, minimum: int = 3) -> str:
    inner = max((len(m.group(1)) for m in re.finditer(r"^(:{3,})", body, re.M)), default=0)
    return ":" * max(minimum, inner + 1)


def container(name: str, body: str, label: str = "") -> str:
    fence = _fence(body)
    head = f"{fence}{name}" + (f"[{label}]" if label else "")
    return f"{head}\n{body.strip()}\n{fence}"


def _join(parts: list[str]) -> str:
    text = " ".join(p for p in parts if p)
    # Bold spans broken across slide lines read as one span.
    text = re.sub(r"\*\* \*\*", " ", text)
    return text.strip()


def _clean_label(text: str) -> str:
    return text.replace("[", "\\[").replace("]", "\\]")


class Writer:
    def __init__(self, deck: dict, manifest: Manifest, lecture: Lecture):
        self.deck = deck
        self.manifest = manifest
        self.lecture = lecture

    # Inline content -----------------------------------------------------

    def segments(self, unit: dict, stepped: bool, state: dict) -> str:
        parts = []
        base = unit["step"]
        for text, step in unit["segments"]:
            if stepped and step > state["step"]:
                state["step"] = step
                parts.append(":step " + text)
            elif not stepped and step > base:
                parts.append(f":answer[{text}]")
            else:
                parts.append(text)
        return _join(parts)

    # Blocks ---------------------------------------------------------------

    def figure(self, unit: dict) -> str:
        name = unit["file"]
        meta = self.deck["figures"].get(name, {"width": 0, "height": 0})
        width, height = meta["width"], meta["height"]
        display = min(width, round(unit["slide_width"] * COLUMN_WIDTH * 1.1)) if width else 0
        if width and display:
            height = round(height * display / width)
            width = display
        src = self.manifest.figure_url(self.lecture, name)
        caption = unit["caption"]
        alt = re.sub(r"[$*`\\]", "", caption) or "Slide figure"
        attrs = [f'src="{src}"', f"width={width}", f"height={height}", f'alt="{alt}"']
        if unit.get("href"):
            attrs.append(f'href="{unit["href"]}"')
        return f"::figure[{_clean_label(caption)}]{{{' '.join(attrs)}}}"

    def display(self, unit: dict, stepped: bool, state: dict) -> list[str]:
        lines = unit["lines"]
        groups: list[list[dict]] = []
        for line in lines:
            if stepped and line["step"] > state["step"] and groups:
                groups.append([line])
            elif groups:
                groups[-1].append(line)
            else:
                groups.append([line])
        blocks = []
        for group in groups:
            marker = stepped and group[0]["step"] > state["step"]
            if marker:
                state["step"] = group[0]["step"]
            blocks.append(("::step\n\n" if marker else "") + self.math_block(group))
        return blocks

    def math_block(self, lines: list[dict]) -> str:
        if len(lines) == 1:
            line = lines[0]
            tag = f" \\tag{{{line['tag']}}}" if line["tag"] else ""
            return f"$$\n{line['latex']}{tag}\n$$"
        xs = [line["x"] for line in lines if line["x"] is not None]
        aligned = len(xs) == len(lines) and max(xs) - min(xs) < 4.0
        rows = []
        for line in lines:
            body = f"{line['left']} &{line['right']}" if aligned else line["latex"]
            if line["tag"]:
                body += f" && ({line['tag']})" if aligned else f" \\qquad ({line['tag']})"
            rows.append(body)
        env = "aligned" if aligned else "gathered"
        return "$$\n\\begin{" + env + "}\n" + " \\\\\n".join(rows) + "\n\\end{" + env + "}\n$$"

    def code(self, unit: dict, stepped: bool, state: dict) -> str:
        lines = unit["lines"]
        starts = []
        current = state["step"] if stepped else lines[0]["step"]
        for number, line in enumerate(lines, start=1):
            if line["step"] > current:
                current = line["step"]
                if number > 1:
                    starts.append(number)
        if stepped:
            state["step"] = max(state["step"], current)
        meta = f' steps="{_ranges(starts)}"' if starts else ""
        body = "\n".join(line["text"] for line in lines)
        return f"```{unit['language']}{meta}\n{body}\n```"

    def table(self, unit: dict, stepped: bool, state: dict) -> str:
        rows = unit["rows"]
        out = []
        for k, row in enumerate(rows):
            cells = list(row["cells"])
            if stepped and k > 0 and row["step"] > state["step"]:
                state["step"] = row["step"]
                cells[0] = ":step " + cells[0]
            out.append("| " + " | ".join(cells) + " |")
            if k == 0:
                out.append("|" + "|".join(" :-: " for _ in cells) + "|")
        return "\n".join(out)

    def items(self, units: list[dict], stepped: bool, state: dict) -> str:
        lines = []
        indent_of = {0: ""}
        counters: dict[int, int] = {}
        for unit in units:
            level = unit["level"]
            indent = "".join("   " for _ in range(level))
            if unit["marker"] == "number":
                marker = f"{unit['number'] or counters.get(level, 0) + 1}."
                counters[level] = unit["number"] or counters.get(level, 0) + 1
            else:
                marker = "-"
            text = self.segments(unit, stepped, state) if stepped else self.segments(unit, False, state)
            lines.append(f"{indent}{marker} {text}")
            indent_of[level] = indent
            # Formulas and wrapped text that belong to the item are indented under it.
            inner = indent + " " * (len(marker) + 1)
            for block in unit.get("blocks", []):
                if block["type"] == "display":
                    body = self.math_block(block["lines"])
                else:
                    body = self.segments(block, False, state)
                lines.append("")
                lines.extend(inner + line if line else "" for line in body.split("\n"))
        return "\n".join(lines)

    def units(self, units: list[dict], stepped: bool = False, state: dict | None = None) -> str:
        state = state if state is not None else {"step": 1}
        out: list[str] = []
        footnotes: list[str] = []
        figures: list[str] = []
        k = 0

        def flush_figures():
            if len(figures) > 1:
                out.append(container("figures", "\n".join(figures)))
            elif figures:
                out.append(figures[0])
            figures.clear()

        while k < len(units):
            unit = units[k]
            kind = unit["type"]
            if kind != "figure" or unit["caption"]:
                flush_figures()
            block_marker = stepped and kind not in ("item", "paragraph", "table", "code", "display") and unit["step"] > state["step"]
            if block_marker:
                state["step"] = unit["step"]
                out.append("::step")
            if kind == "item":
                group = [unit]
                while k + 1 < len(units) and units[k + 1]["type"] == "item":
                    k += 1
                    group.append(units[k])
                first = group[0]
                if stepped and first["step"] > state["step"]:
                    state["step"] = first["step"]
                    out.append("::step")
                out.append(self.items(group, stepped, state))
            elif kind == "paragraph":
                if stepped and unit["step"] > state["step"]:
                    state["step"] = unit["step"]
                    out.append("::step")
                out.append(self.segments(unit, stepped, state))
            elif kind == "footnote":
                footnotes.append(self.segments(unit, False, state))
            elif kind == "display":
                out.extend(self.display(unit, stepped, state))
            elif kind == "code":
                if stepped and unit["step"] > state["step"]:
                    state["step"] = unit["step"]
                    out.append("::step")
                out.append(self.code(unit, stepped, state))
            elif kind == "table":
                if stepped and unit["step"] > state["step"]:
                    state["step"] = unit["step"]
                    out.append("::step")
                out.append(self.table(unit, stepped, state))
            elif kind == "figure":
                if unit["caption"]:
                    out.append(self.figure(unit))
                else:
                    figures.append(self.figure(unit))
            elif kind == "block":
                out.append(self.block(unit))
            k += 1
        flush_figures()
        if footnotes:
            out.append(container("aside", "\n\n".join(footnotes)))
        return "\n\n".join(part for part in out if part)

    def block(self, unit: dict) -> str:
        title = unit["title"]
        if SOLUTION.match(re.sub(r"[*$]", "", title)):
            return self.solution(unit["units"], title)
        body = self.units(unit["units"])
        if PROBLEM.match(re.sub(r"[*$]", "", title)):
            return container("problem", body, "" if title == "Problem" else title)
        return container("block", body, title)

    def solution(self, units: list[dict], title: str) -> str:
        steps = set(_steps(units))
        if len(steps) > 1:
            state = {"step": min(steps)}
            body = container("steps", self.units(units, stepped=True, state=state))
        else:
            body = self.units(units)
        label = "" if title == "Solution" else title
        return container("solution", body, label)

    # Document -------------------------------------------------------------

    def render(self) -> str:
        out: list[str] = []
        section = None
        last_heading = None
        subsections = any(s["level"] > 1 for f in self.deck["frames"] for s in f["sections"])
        frame_level = "####" if subsections else "###"
        for frame in self.deck["frames"]:
            for entry in frame["sections"]:
                if entry["level"] == 1:
                    out.append(f"## {entry['title']}")
                    section = entry["title"]
                else:
                    out.append(f"### {entry['title']}")
                last_heading = None
            if frame["skip"]:
                continue
            title = frame["title"].strip()
            units = frame["units"]
            if SOLUTION.match(title):
                out.append(self.solution(units, title))
                continue
            if title and title != section and title != last_heading:
                out.append(f"{frame_level} {title}")
                last_heading = title
            body = self.units(units)
            answer = _revealed_after_problem(units)
            if answer:
                body = "\n\n".join(part for part in (self.units(units[:-answer]), self.solution(units[-answer:], "Solution")) if part)
            if body:
                out.append(body)
        text = "\n\n".join(out).strip() + "\n"
        return re.sub(r"\n{3,}", "\n\n", text)


def _steps(units: list[dict]):
    """Every overlay step used anywhere in the units, down to single lines and table rows."""
    for unit in units:
        yield unit["step"]
        yield from (step for _, step in unit.get("segments", []))
        yield from (line["step"] for line in unit.get("lines", []))
        yield from (row["step"] for row in unit.get("rows", []))
        yield from _steps(unit.get("blocks", []))
        if unit["type"] == "block":
            yield from _steps(unit["units"])


def _revealed_after_problem(units: list[dict]) -> int:
    """How many trailing units the slide revealed after a problem block: they form its solution."""
    last = max((k for k, unit in enumerate(units)
                if unit["type"] == "block" and PROBLEM.match(re.sub(r"[*$]", "", unit["title"]))), default=None)
    if last is None:
        return 0
    trailing = units[last + 1:]
    problem_step = max(_steps(units[last]["units"]), default=1)
    if trailing and all(unit["type"] != "block" for unit in trailing) and min(_steps(trailing)) > problem_step:
        return len(trailing)
    return 0


def _ranges(numbers: list[int]) -> str:
    parts = []
    start = previous = None
    for n in numbers:
        if start is None:
            start = previous = n
        elif n == previous + 1:
            previous = n
        else:
            parts.append(f"{start}-{previous}" if previous != start else str(start))
            start = previous = n
    if start is not None:
        parts.append(f"{start}-{previous}" if previous != start else str(start))
    return ",".join(parts)


def render(deck: dict, manifest: Manifest, lecture: Lecture) -> str:
    return Writer(deck, manifest, lecture).render()
