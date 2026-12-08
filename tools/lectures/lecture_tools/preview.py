"""Render slide frames as images for side-by-side review with the lecture page."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from .deck import frame_groups
from .manifest import Lecture, Manifest


def render_page(doc: pymupdf.Document, index: int, zoom: float) -> Image.Image:
    pix = doc[index].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def sheet(tiles: list[tuple[str, Image.Image]], columns: int) -> Image.Image:
    width, height = tiles[0][1].size
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width + (columns - 1) * 8, rows * height + (rows - 1) * 8), "#888")
    for k, (label, tile) in enumerate(tiles):
        tile = tile.copy()
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, 0, 9 * len(label) + 8, 18], fill="#ffeb3b")
        draw.text((4, 3), label, fill="black")
        canvas.paste(tile, ((k % columns) * (width + 8), (k // columns) * (height + 8)))
    return canvas


def preview(manifest: Manifest, lecture: Lecture, frames: list[int] | None = None, overlays: bool = False,
            zoom: float = 1.5, columns: int = 3, per_sheet: int = 9) -> list[Path]:
    """Write contact sheets of each frame's last overlay, plus overlay strips when asked."""
    doc = pymupdf.open(lecture.pdf)
    out_dir = manifest.build_dir(lecture) / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = frame_groups(doc)
    chosen = [(k + 1, pages) for k, pages in enumerate(groups) if not frames or k + 1 in frames]
    written: list[Path] = []
    tiles = [(f"frame {n} (p{pages[-1] + 1})", render_page(doc, pages[-1], zoom)) for n, pages in chosen]
    for start in range(0, len(tiles), per_sheet):
        path = out_dir / f"sheet-{start // per_sheet + 1:02d}.png"
        sheet(tiles[start:start + per_sheet], columns).save(path)
        written.append(path)
    if overlays:
        for n, pages in chosen:
            if len(pages) > 1:
                strip = [(f"frame {n} step {k + 1}", render_page(doc, p, zoom)) for k, p in enumerate(pages)]
                path = out_dir / f"frame-{n:02d}-steps.png"
                sheet(strip, min(4, len(strip))).save(path)
                written.append(path)
    return written
