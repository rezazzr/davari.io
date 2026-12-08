"""Command line interface: ``uv run --project tools/lectures lectures <command>``."""

from __future__ import annotations

import argparse
import re
import shutil
import sys

from . import check as checker
from .deck import extract, load
from .manifest import Lecture, Manifest, load_manifest
from .markdown import render
from .preview import preview


def _publish_figures(manifest: Manifest, lecture: Lecture, markdown: str) -> int:
    source = manifest.build_dir(lecture) / "figures"
    target = manifest.figure_dir(lecture)
    copied = 0
    for path in sorted(source.glob("*.webp")):
        if manifest.figure_url(lecture, path.name) in markdown:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / path.name)
            copied += 1
    return copied


def cmd_extract(manifest: Manifest, lectures: list[Lecture], args) -> int:
    for lecture in lectures:
        deck = extract(manifest, lecture)
        frames = sum(1 for frame in deck["frames"] if not frame["skip"])
        print(f"{lecture.key}: {frames} frames, {len(deck['figures'])} figures")
    return 0


def cmd_draft(manifest: Manifest, lectures: list[Lecture], args) -> int:
    for lecture in lectures:
        deck = load(manifest, lecture)
        markdown = render(deck, manifest, lecture)
        build = manifest.build_dir(lecture)
        build.mkdir(parents=True, exist_ok=True)
        (build / "draft.md").write_text(markdown, encoding="utf-8")
        if args.stdout:
            sys.stdout.write(markdown)
            continue
        target = manifest.markdown_path(lecture)
        if target.exists() and not args.force:
            print(f"{lecture.key}: kept the curated {target.relative_to(manifest.root)}; "
                  f"the new draft is in {(build / 'draft.md').relative_to(manifest.root)}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        copied = _publish_figures(manifest, lecture, markdown)
        print(f"{lecture.key}: wrote {target.relative_to(manifest.root)} and {copied} figures")
    return 0


def cmd_figures(manifest: Manifest, lectures: list[Lecture], args) -> int:
    for lecture in lectures:
        load(manifest, lecture)
        target = manifest.markdown_path(lecture)
        markdown = target.read_text(encoding="utf-8") if target.exists() else ""
        copied = _publish_figures(manifest, lecture, markdown)
        print(f"{lecture.key}: published {copied} figures")
    return 0


def cmd_check(manifest: Manifest, lectures: list[Lecture], args) -> int:
    failed = 0
    for lecture in lectures:
        target = manifest.markdown_path(lecture)
        if not target.exists():
            print(f"{lecture.key}: no page yet ({target.relative_to(manifest.root)})")
            failed += 1
            continue
        markdown = target.read_text(encoding="utf-8")
        report = checker.compare(load(manifest, lecture), markdown)
        missing_figures = [
            src for src in _figure_sources(markdown)
            if not (manifest.root / "public" / src.lstrip("/")).exists()
        ]
        status = "ok" if report.ok and not missing_figures else "differs"
        print(f"{lecture.key}: {status}")
        if report.missing:
            print("  missing from the page: " + _format(report.missing, report.where))
        if report.titles and args.verbose:
            print("  title words not on the page (merged or shortened headings): " + _format(report.titles))
        if report.extra and args.verbose:
            print("  only on the page: " + _format(report.extra))
        for correction in report.unused:
            print(f"  correction not found in the slides: {correction}")
        for src in missing_figures:
            print(f"  figure not found: {src}")
        if not report.ok or missing_figures:
            failed += 1
    return 1 if failed and args.strict else 0


def _figure_sources(markdown: str) -> list[str]:
    return re.findall(r'src="([^"]+)"', markdown)


def _format(counts, where=None) -> str:
    parts = []
    for token, count in counts.most_common():
        frames = ""
        if where and token in where:
            frames = " (frames " + ",".join(str(n) for n in sorted(set(where[token]))[:6]) + ")"
        parts.append(f"{token}×{count}{frames}")
    return ", ".join(parts)


def cmd_preview(manifest: Manifest, lectures: list[Lecture], args) -> int:
    frames = [int(n) for n in args.frames.split(",")] if args.frames else None
    for lecture in lectures:
        for path in preview(manifest, lecture, frames=frames, overlays=args.overlays):
            print(path.relative_to(manifest.root))
    return 0


def cmd_list(manifest: Manifest, lectures: list[Lecture], args) -> int:
    for lecture in lectures:
        page = manifest.markdown_path(lecture)
        state = "page" if page.exists() else "no page"
        print(f"{lecture.key:22s} {lecture.pdf.relative_to(manifest.root)}  [{state}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lectures", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler, help_text: str):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("targets", nargs="*", help="course, course/lecture-N or course/N (default: all)")
        p.set_defaults(handler=handler)
        return p

    command("list", cmd_list, "list the lectures in the manifest")
    command("extract", cmd_extract, "extract decks into build/<course>/<lecture>/deck.json and figures")
    draft = command("draft", cmd_draft, "write Markdown pages and publish their figures")
    draft.add_argument("--force", action="store_true", help="overwrite curated pages")
    draft.add_argument("--stdout", action="store_true", help="print the draft instead of writing it")
    command("figures", cmd_figures, "publish the figures referenced by the curated pages")
    check = command("check", cmd_check, "compare pages with their decks word by word")
    check.add_argument("--strict", action="store_true", help="exit with an error when a page differs")
    check.add_argument("--verbose", action="store_true", help="also list words found only on the page")
    view = command("preview", cmd_preview, "render frame contact sheets for review")
    view.add_argument("--frames", help="comma separated frame numbers")
    view.add_argument("--overlays", action="store_true", help="also render each overlay step")

    args = parser.parse_args(argv)
    manifest = load_manifest()
    return args.handler(manifest, manifest.select(args.targets), args)


if __name__ == "__main__":
    raise SystemExit(main())
