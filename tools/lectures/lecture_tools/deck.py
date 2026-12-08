"""Extract a whole slide deck into a JSON description plus figure files."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pymupdf
from PIL import Image

from .frames import SKIPPED_TITLES, analyze_frame
from .manifest import Lecture, Manifest
from .pdfpage import detect_theme, read_slide
from .rows import build_rows

FORMAT_VERSION = 1
EXTRACTOR_MODULES = ("pdfpage.py", "rows.py", "frames.py", "deck.py")


def extractor_fingerprint() -> str:
    """Cached extractions are rebuilt whenever the extractor code changes."""
    digest = hashlib.sha1()
    package = Path(__file__).parent
    for name in EXTRACTOR_MODULES:
        digest.update((package / name).read_bytes())
    return digest.hexdigest()[:12]


def frame_groups(doc: pymupdf.Document) -> list[list[int]]:
    """Beamer gives every overlay of a frame the same page label."""
    groups: list[list[int]] = []
    previous = None
    for index in range(doc.page_count):
        label = doc[index].get_label() or str(index + 1)
        if groups and label == previous:
            groups[-1].append(index)
        else:
            groups.append([index])
        previous = label
    return groups


def export_image(doc: pymupdf.Document, xref: int, destination: Path) -> tuple[int, int]:
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    smask = doc.extract_image(xref).get("smask", 0)
    if smask:
        mask = pymupdf.Pixmap(doc, smask)
        if (mask.width, mask.height) == (pix.width, pix.height):
            pix = pymupdf.Pixmap(pix, mask)
    if pix.n == 1 and not pix.alpha:
        mode = "L"
    elif pix.n == 2:
        mode = "LA"
    elif pix.alpha:
        mode = "RGBA"
    else:
        mode = "RGB"
    image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    if mode in ("L", "LA"):
        image = image.convert("RGBA" if mode == "LA" else "RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lossless, lossy = io.BytesIO(), io.BytesIO()
    image.save(lossless, "WEBP", lossless=True, method=6)
    image.save(lossy, "WEBP", quality=90, method=6)
    data = lossless if lossless.tell() <= 1.25 * lossy.tell() else lossy
    destination.write_bytes(data.getvalue())
    return image.width, image.height


def extract(manifest: Manifest, lecture: Lecture) -> dict:
    doc = pymupdf.open(lecture.pdf)
    theme = detect_theme(doc)
    groups = frame_groups(doc)
    toc = doc.get_toc(simple=True)
    out_dir = manifest.build_dir(lecture)
    figure_dir = out_dir / "figures"

    page_to_frame = {page: k for k, pages in enumerate(groups) for page in pages}
    section_starts: dict[int, list[tuple[int, str]]] = {}
    for level, title, page in toc:
        if page >= 1 and page - 1 in page_to_frame:
            section_starts.setdefault(page_to_frame[page - 1], []).append((level, title.strip()))

    figures: dict[int, str] = {}
    figure_meta: dict[str, dict] = {}
    frames = []
    for k, pages in enumerate(groups):
        slides = [read_slide(doc, index, theme) for index in pages]
        final = slides[-1]
        title = final.title
        skip = title.strip().lower() in SKIPPED_TITLES or (k == 0 and not title)
        if not skip:
            for slide in slides:
                for image in slide.images:
                    if image.xref not in figures:
                        name = f"figure-{len(figures) + 1:02d}.webp"
                        figures[image.xref] = name
                        width, height = export_image(doc, image.xref, figure_dir / name)
                        figure_meta[name] = {"width": width, "height": height}
        frame = {
            "number": k + 1,
            "label": final.label,
            "pages": [index + 1 for index in pages],
            "title": title,
            "sections": [{"level": level, "title": text} for level, text in section_starts.get(k, [])],
            "skip": skip,
        }
        if not skip:
            analysis = analyze_frame(slides, {"figures": figures, "code_language": lecture.code_language})
            frame["overlays"] = analysis["overlays"]
            frame["units"] = analysis["units"]
            frame["text"] = _frame_text(final)
        frames.append(frame)

    deck = {
        "format": FORMAT_VERSION,
        "extractor": extractor_fingerprint(),
        "course": lecture.course,
        "lecture": lecture.number,
        "slug": lecture.slug,
        "source": lecture.pdf.relative_to(manifest.root).as_posix(),
        "title": (doc.metadata or {}).get("title", ""),
        "figures": figure_meta,
        "frames": frames,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "deck.json").write_text(json.dumps(deck, indent=1, ensure_ascii=False), encoding="utf-8")
    return deck


def _frame_text(slide) -> str:
    glyphs = [g for g in slide.glyphs if not (g.white and g.size < 7.5 and g.c.isdigit())]
    rows = build_rows(glyphs, slide.rules)
    return "\n".join(row.text for row in rows)


def load(manifest: Manifest, lecture: Lecture) -> dict:
    path = manifest.build_dir(lecture) / "deck.json"
    if not path.exists():
        return extract(manifest, lecture)
    deck = json.loads(path.read_text(encoding="utf-8"))
    stale = deck.get("format") != FORMAT_VERSION or deck.get("extractor") != extractor_fingerprint()
    if stale or path.stat().st_mtime < lecture.pdf.stat().st_mtime:
        return extract(manifest, lecture)
    return deck
