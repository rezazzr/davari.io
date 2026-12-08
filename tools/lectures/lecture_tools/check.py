"""Compare a lecture page with its source deck, word by word."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import yaml

from .rows import SYMBOLS

GREEK_COMMANDS = {cmd.lstrip("\\"): char for char, cmd in SYMBOLS.items() if "\u0370" <= char <= "\u03ff"}
TOKEN = re.compile(r"[^\W\d_]+|\d+")
DEFAULT_LABELS = {"problem": "Problem", "solution": "Solution"}


ACCENTS = re.compile(r"[ˆ˜¯˙¨´ˇ˘`]")


def token_list(text: str) -> list[str]:
    # Accents such as the hat in \hat{\delta} are separate glyphs in the PDF.
    return [t.lower() for t in TOKEN.findall(ACCENTS.sub(" ", text))]


def tokens(text: str) -> Counter[str]:
    return Counter(token_list(text))


FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
ARROW = re.compile(r"\s*(?:→|->)\s*")


def corrections(markdown: str) -> list[tuple[str, str]]:
    """Corrections recorded in the page's front matter, as (slide wording, page wording) pairs."""
    match = FRONT_MATTER.match(markdown)
    data = (yaml.safe_load(match.group(1)) if match else None) or {}
    pairs = []
    for entry in data.get("corrections") or []:
        if isinstance(entry, dict):
            pairs.append((str(entry.get("from", "")), str(entry.get("to", ""))))
            continue
        parts = ARROW.split(str(entry), maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"A correction needs the form 'slide wording → page wording': {entry!r}")
        pairs.append((parts[0], parts[1]))
    return pairs


def _replace(sequence: list[str], old: list[str], new: list[str]) -> tuple[list[str], int]:
    out: list[str] = []
    hits = i = 0
    while i < len(sequence):
        if sequence[i:i + len(old)] == old:
            out.extend(new)
            i += len(old)
            hits += 1
        else:
            out.append(sequence[i])
            i += 1
    return out, hits


def _prose(text: str) -> str:
    """Remove Markdown, directive and LaTeX syntax from a line of prose."""
    text = re.sub(r"(?<=\w)\*{1,2}(?=\w)", "", text)
    text = re.sub(r":step\b", " ", text)
    text = re.sub(r":answer\[", " [", text)
    text = re.sub(r"\]\((?:https?://|/|#)[^)]*\)", "]", text)
    text = re.sub(r"</?(?:sup|sub|br|span|div|a|em|strong|code|small|kbd|img)\b[^>]*>", " ", text)
    text = re.sub(r"\\(?:begin|end)\{[a-z*]+\}", " ", text)
    text = re.sub(r"\\(?:tag|text|mathrm|mathbb|mathbf|mathfrak|mathcal|texttt|operatorname)\b", " ", text)
    return re.sub(r"\\([A-Za-z]+)", lambda m: f" {GREEK_COMMANDS.get(m.group(1), '')} ", text)


def markdown_text(markdown: str) -> str:
    """Reduce lecture Markdown to the words a reader sees. Code is kept verbatim."""
    text = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.S)
    lines = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            lines.append(line)
            continue
        directive = re.match(r"^\s*:{3,}(\w+)(?:\[(.*)\])?", line)
        if directive:
            name, label = directive.group(1), directive.group(2)
            lines.append(_prose(label) if label is not None else DEFAULT_LABELS.get(name, ""))
            continue
        if re.match(r"^\s*:{2}step\s*$|^\s*:{3,}\s*$", line):
            continue
        figure = re.match(r"^\s*::figure\[(.*)\]\{.*\}\s*$", line)
        if figure:
            lines.append(_prose(figure.group(1)))
            continue
        line = re.sub(r"^\s*(\d+\.|[-*+])\s+", "", line)
        # Inline code stays verbatim; everything else loses its markup.
        pieces = re.split(r"(`[^`]*`)", line)
        lines.append("".join(piece[1:-1] if piece.startswith("`") else _prose(piece) for piece in pieces))
    return "\n".join(lines)


@dataclass
class Report:
    missing: Counter[str]
    titles: Counter[str]
    extra: Counter[str]
    where: dict[str, list[int]]
    unused: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unused


def source_tokens(deck: dict) -> tuple[list[str], list[str], dict[str, list[int]]]:
    """Words on the slides in reading order, split into body text and the titles that curation may merge."""
    body: list[str] = []
    titles: list[str] = []
    where: dict[str, list[int]] = {}
    previous_title = None
    section = None
    for frame in deck["frames"]:
        for entry in frame["sections"]:
            titles.extend(token_list(entry["title"]))
            if entry["level"] == 1:
                section = entry["title"]
        if frame["skip"]:
            continue
        title = frame["title"].strip()
        if title != previous_title and title != section:
            titles.extend(token_list(title))
        previous_title = title
        text = re.sub(r"(?m)^Figure:\s*", "", frame["text"])
        frame_tokens = token_list(text)
        body.extend(frame_tokens)
        for token in set(frame_tokens):
            where.setdefault(token, []).append(frame["number"])
    return body, titles, where


def compare(deck: dict, markdown: str) -> Report:
    """Compare the page with its slides after applying the page's recorded corrections in order."""
    body, titles, where = source_tokens(deck)
    unused = []
    for old, new in corrections(markdown):
        before, after = token_list(_prose(old)), token_list(_prose(new))
        if not before:
            continue
        body, hits = _replace(body, before, after)
        titles, more = _replace(titles, before, after)
        if not hits + more:
            unused.append(f"{old} → {new}")
    source, heading_words = Counter(body), Counter(titles)
    page = tokens(markdown_text(markdown))
    missing = source - page
    left = page - source
    return Report(missing=missing, titles=heading_words - left, extra=left - heading_words, where=where, unused=unused)
