"""Locate the repository and read the lecture manifest."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

MANIFEST = Path("tools/lectures/manifest.toml")


@dataclass(frozen=True)
class Lecture:
    course: str
    number: int
    pdf: Path
    code_language: str

    @property
    def slug(self) -> str:
        return f"lecture-{self.number}"

    @property
    def key(self) -> str:
        return f"{self.course}/{self.slug}"


@dataclass(frozen=True)
class Manifest:
    root: Path
    content: Path
    figures: Path
    build: Path
    lectures: tuple[Lecture, ...]

    def markdown_path(self, lecture: Lecture) -> Path:
        return self.content / lecture.course / f"{lecture.slug}.md"

    def figure_dir(self, lecture: Lecture) -> Path:
        return self.figures / lecture.course / lecture.slug

    def figure_url(self, lecture: Lecture, name: str) -> str:
        public = self.root / "public"
        return "/" + (self.figure_dir(lecture) / name).relative_to(public).as_posix()

    def build_dir(self, lecture: Lecture) -> Path:
        return self.build / lecture.course / lecture.slug

    def select(self, targets: list[str]) -> list[Lecture]:
        """Resolve targets such as ``comp335``, ``comp335/lecture-2`` or ``comp335/2``."""
        if not targets:
            return list(self.lectures)
        chosen: list[Lecture] = []
        for target in targets:
            course, _, rest = target.strip("/").partition("/")
            matches = [lecture for lecture in self.lectures if lecture.course == course]
            if rest:
                number = rest.removeprefix("lecture-")
                matches = [lecture for lecture in matches if str(lecture.number) == number]
            if not matches:
                raise SystemExit(f"No lecture matches {target!r}")
            chosen.extend(lecture for lecture in matches if lecture not in chosen)
        return chosen


def find_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / MANIFEST).is_file():
            return folder
    package_root = Path(__file__).resolve().parents[3]
    if (package_root / MANIFEST).is_file():
        return package_root
    raise SystemExit(f"Could not find {MANIFEST} above {here}")


def load_manifest(root: Path | None = None) -> Manifest:
    root = root or find_root()
    data = tomllib.loads((root / MANIFEST).read_text(encoding="utf-8"))
    paths = data["paths"]
    lectures = []
    for course in data["courses"]:
        source = root / course["source"]
        for number, deck in enumerate(course["decks"], start=1):
            lectures.append(
                Lecture(
                    course=course["slug"],
                    number=number,
                    pdf=source / deck,
                    code_language=course.get("code_language", "text"),
                )
            )
    return Manifest(
        root=root,
        content=root / paths["content"],
        figures=root / paths["figures"],
        build=root / paths["build"],
        lectures=tuple(lectures),
    )
