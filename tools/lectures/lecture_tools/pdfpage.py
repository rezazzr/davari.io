"""Read the drawable content of Beamer slides and separate it from the theme."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf

Rect = tuple[float, float, float, float]

FONT_ROLES = (
    (re.compile(r"^CMTT|^SFTT|MONO", re.I), "tt"),
    (re.compile(r"^CMMIB?\d|^CMMI$"), "mi"),
    (re.compile(r"^CMBSY|^CMSY"), "sy"),
    (re.compile(r"^CMEX"), "ex"),
    (re.compile(r"^MSBM"), "bb"),
    (re.compile(r"^MSAM"), "am"),
    (re.compile(r"^EUFM"), "frak"),
    (re.compile(r"^(CMSSI|CMTI|CMSL|CMSSSL|CMBXTI)"), "it"),
    (re.compile(r"^(CMSSBX|CMBX|CMSSDC|CMB\d)"), "bf"),
)

TEXT_FLAGS = pymupdf.TEXT_MEDIABOX_CLIP | pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_PRESERVE_LIGATURES
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


def font_role(font: str) -> str:
    name = font.split("+")[-1]
    for pattern, role in FONT_ROLES:
        if pattern.search(name):
            return role
    return "rm"


@dataclass
class Glyph:
    c: str
    font: str
    role: str
    size: float
    color: int
    x0: float
    x1: float
    top: float
    bottom: float
    base: float
    uid: int = 0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def white(self) -> bool:
        return self.color == 0xFFFFFF

    @property
    def colored(self) -> bool:
        r, g, b = (self.color >> 16) & 255, (self.color >> 8) & 255, self.color & 255
        return max(r, g, b) - min(r, g, b) > 40

    def key(self) -> tuple:
        return (self.c, round(self.x0, 1), round(self.base, 1))


@dataclass
class Rule:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def horizontal(self) -> bool:
        return (self.x1 - self.x0) >= (self.y1 - self.y0)

    @property
    def y(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def length(self) -> float:
        return max(self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class Fill:
    rect: Rect
    color: tuple[float, float, float]

    @property
    def lightness(self) -> float:
        return sum(self.color) / 3


@dataclass
class PlacedImage:
    xref: int
    bbox: Rect
    width: int
    height: int


@dataclass
class Link:
    rect: Rect
    uri: str


@dataclass
class Slide:
    """Everything drawn on one PDF page, minus the Beamer chrome."""

    index: int
    label: str
    width: float
    height: float
    title: str
    glyphs: list[Glyph] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    bullets: list[Rect] = field(default_factory=list)
    images: list[PlacedImage] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


@dataclass
class Theme:
    header_bottom: float
    footer_top: float
    chrome_images: set[int]


def _rect(r) -> Rect:
    return (float(r[0]), float(r[1]), float(r[2]), float(r[3]))


def detect_theme(doc: pymupdf.Document) -> Theme:
    header, footer = [], []
    image_pages: Counter[int] = Counter()
    for page in doc:
        width, height = page.rect.width, page.rect.height
        for path in page.get_drawings():
            r = path["rect"]
            if path.get("fill") is None or r.width < 0.3 * width:
                continue
            if r.y0 <= 0.5 and r.height < 0.25 * height:
                header.append(r.y1)
            elif r.y1 >= height - 0.5 and r.height < 0.15 * height:
                footer.append(r.y0)
        for xref in {info[0] for info in page.get_images(full=True)}:
            image_pages[xref] += 1
    pages = max(doc.page_count, 1)
    height = doc[0].rect.height if doc.page_count else 0
    return Theme(
        header_bottom=max(header) if header else 0.0,
        footer_top=min(footer) if footer else height,
        chrome_images={xref for xref, count in image_pages.items() if count >= max(3, pages * 0.5)},
    )


# TeX's math extension font has no Unicode mapping; MuPDF still reports glyph names.
GLYPH_NAMES = (
    ("braceleft", "{"), ("braceright", "}"), ("parenleft", "("), ("parenright", ")"),
    ("bracketleft", "["), ("bracketright", "]"), ("floorleft", "⌊"), ("floorright", "⌋"),
    ("ceilingleft", "⌈"), ("ceilingright", "⌉"), ("angbracketleft", "⟨"), ("angbracketright", "⟩"),
    ("vextendsingle", "|"), ("vextenddouble", "‖"), ("slash", "/"), ("backslash", "\\"),
    ("radical", "√"), ("summation", "∑"), ("product", "∏"), ("coproduct", "∐"), ("contintegral", "∮"),
    ("integral", "∫"), ("unionmulti", "⨄"), ("unionsq", "⨆"), ("union", "⋃"), ("intersection", "⋂"),
    ("logicaland", "⋀"), ("logicalor", "⋁"), ("circleplus", "⨁"), ("circlemultiply", "⨂"),
    ("circledot", "⨀"),
)


def glyph_name_to_char(name: str) -> str:
    for prefix, char in GLYPH_NAMES:
        if name.startswith(prefix):
            return char
    return "\ufffd"


def _traced_names(page: pymupdf.Page) -> list[tuple[str, float, float]]:
    """Glyph names and origins (top-left coordinates) from MuPDF's trace device."""
    mupdf = pymupdf.mupdf
    buffer = mupdf.fz_new_buffer(4096)
    output = mupdf.FzOutput(buffer)
    device = mupdf.fz_new_trace_device(output)
    mupdf.fz_run_page(page.this, device, mupdf.FzMatrix(), mupdf.FzCookie())
    mupdf.fz_close_device(device)
    output.fz_close_output()
    xml = bytes(mupdf.fz_buffer_extract(buffer)).decode("utf-8", "replace")
    height = page.rect.height
    return [
        (name, float(x), height - float(y))
        for code, name, x, y in re.findall(r'<g unicode="([^"]*)" glyph="([^"]*)" x="([^"]*)" y="([^"]*)"', xml)
        if code == "\ufffd"
    ]


NEGATED = {
    "=": "≠", "∈": "∉", "⊂": "⊄", "⊆": "⊈", "⊃": "⊅", "⊇": "⊉", "≡": "≢", "∼": "≁", "|": "∤", "∣": "∤",
    "→": "↛", "↔": "↮", "∃": "∄", "<": "≮", ">": "≯", "≤": "≰", "≥": "≱",
}


def _merge_negations(glyphs: list[Glyph]) -> list[Glyph]:
    """TeX's \\not is a slash drawn over the next relation: fold the pair into one symbol."""
    slashes = [g for g in glyphs if g.c in ("\u0338", "̸")]
    for slash in slashes:
        target = min(
            (g for g in glyphs if g is not slash and g.c in NEGATED and abs(g.base - slash.base) < 1.0
             and -1.0 <= g.x0 - slash.x0 <= 6.0),
            key=lambda g: abs(g.x0 - slash.x0),
            default=None,
        )
        if target is not None:
            target.c = NEGATED[target.c]
            target.role = "sy"
            glyphs.remove(slash)
    return glyphs


def _glyphs(page: pymupdf.Page) -> list[Glyph]:
    glyphs: list[Glyph] = []
    data = page.get_text("rawdict", flags=TEXT_FLAGS)
    for block in data["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                font = span["font"].split("+")[-1]
                role = font_role(font)
                for ch in span["chars"]:
                    c = ch["c"]
                    if not c or c.isspace():
                        continue
                    x0, top, x1, bottom = ch["bbox"]
                    # Split ligatures evenly so their letters keep their order.
                    letters = LIGATURES.get(c, c)
                    width = (x1 - x0) / len(letters)
                    for k, letter in enumerate(letters):
                        glyphs.append(
                            Glyph(
                                c=letter,
                                font=font,
                                role=role,
                                size=round(span["size"], 2),
                                color=span["color"],
                                x0=x0 + k * width,
                                x1=x0 + (k + 1) * width,
                                top=top,
                                bottom=bottom,
                                base=ch["origin"][1],
                            )
                        )
    glyphs = _merge_negations(glyphs)
    unknown = [g for g in glyphs if g.c == "\ufffd"]
    if unknown:
        traced = _traced_names(page)
        for glyph in unknown:
            match = min(traced, key=lambda t: abs(t[1] - glyph.x0) + abs(t[2] - glyph.base), default=None)
            if match and abs(match[1] - glyph.x0) + abs(match[2] - glyph.base) < 2.0:
                glyph.c = glyph_name_to_char(match[0])
    return glyphs


def _is_dark(color) -> bool:
    return color is not None and sum(color[:3]) / 3 < 0.35


def _drawings(page: pymupdf.Page, theme: Theme) -> tuple[list[Rule], list[Fill], list[Rect]]:
    rules: list[Rule] = []
    fills: list[Fill] = []
    clips: list[Rect] = []
    width = page.rect.width
    for path in page.get_drawings(extended=True):
        kind = path.get("type")
        if kind == "clip":
            r = path.get("scissor")
            if r is not None and 2.5 <= r.width <= 10.5 and abs(r.width - r.height) < 0.6:
                clips.append(_rect(r))
            continue
        if kind not in ("f", "s", "fs"):
            continue
        r = path["rect"]
        if r.y1 <= theme.header_bottom + 0.5 or r.y0 >= theme.footer_top - 0.5:
            continue
        # Navigation symbols sit just above the footer on the right.
        if r.y0 >= theme.footer_top - 18 and r.x0 >= width * 0.55 and r.height < 12:
            continue
        stroke = path.get("color")
        fill = path.get("fill")
        if kind in ("f", "fs") and fill is not None:
            thin = r.height <= 1.3 or r.width <= 1.3
            if thin and _is_dark(fill):
                rules.append(Rule(r.x0, r.y0, r.x1, r.y1))
            elif not thin:
                fills.append(Fill(_rect(r), tuple(fill[:3])))
        if kind in ("s", "fs") and _is_dark(stroke):
            for item in path["items"]:
                if item[0] == "l":
                    p, q = item[1], item[2]
                    if abs(p.y - q.y) < 0.3 or abs(p.x - q.x) < 0.3:
                        rules.append(Rule(min(p.x, q.x), min(p.y, q.y), max(p.x, q.x), max(p.y, q.y)))
                elif item[0] == "re":
                    rr = item[1]
                    if rr.height <= 1.3 or rr.width <= 1.3:
                        rules.append(Rule(rr.x0, rr.y0, rr.x1, rr.y1))
    return _dedupe_rules(rules), fills, clips


def _dedupe_rules(rules: list[Rule]) -> list[Rule]:
    seen = set()
    unique = []
    for rule in rules:
        key = (round(rule.x0, 1), round(rule.y0, 1), round(rule.x1, 1), round(rule.y1, 1))
        if key not in seen:
            seen.add(key)
            unique.append(rule)
    return unique


def read_slide(doc: pymupdf.Document, index: int, theme: Theme) -> Slide:
    page = doc[index]
    glyphs = _glyphs(page)
    title_glyphs = [g for g in glyphs if g.base <= theme.header_bottom + 0.5]
    body = [g for g in glyphs if theme.header_bottom + 0.5 < g.base < theme.footer_top - 0.5]
    for uid, glyph in enumerate(body):
        glyph.uid = uid
    rules, fills, clips = _drawings(page, theme)
    images = []
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref", 0)
        if not xref or xref in theme.chrome_images:
            continue
        bbox = _rect(info["bbox"])
        if bbox[1] >= theme.footer_top - 0.5:
            continue
        images.append(PlacedImage(xref, bbox, info.get("width", 0), info.get("height", 0)))
    links = [
        Link(_rect(link["from"]), link["uri"])
        for link in page.get_links()
        if link.get("kind") == pymupdf.LINK_URI and link.get("uri")
    ]
    return Slide(
        index=index,
        label=page.get_label() or str(index + 1),
        width=page.rect.width,
        height=page.rect.height,
        title=_plain(title_glyphs),
        glyphs=body,
        rules=rules,
        fills=fills,
        bullets=clips,
        images=images,
        links=links,
    )


def _plain(glyphs: list[Glyph]) -> str:
    """Join glyphs on a single line, inserting spaces at word gaps."""
    text = ""
    previous = None
    for glyph in sorted(glyphs, key=lambda g: (round(g.base), g.x0)):
        if previous is not None:
            gap = glyph.x0 - previous.x1
            if gap > 0.18 * glyph.size or abs(glyph.base - previous.base) > glyph.size:
                text += " "
        text += glyph.c
        previous = glyph
    return text.strip()
