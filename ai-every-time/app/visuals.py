"""Course visuals: an infographic for each lesson and explainer videos, drawn by the site itself.

Each course with visuals has a file in app/course_visuals/, named after the course's slug:

    {"infographics": {"<lesson id>": {...}}, "explainers": {"<lesson id>": {...}}}

An infographic is a title, a subtitle, three to six panels and a takeaway. An explainer is a short animated video in
the instructor's voice: a title card, four to nine scenes, then an end card. Each scene is a panel with what the
instructor says over it. Panels come in a few kinds that the site lays out and animates the same way for every course
(static/visuals.js): numbered steps, a side-by-side comparison, big numbers, rows of coloured blocks (folds, layers,
time windows), bars, code, a checklist, a definition, a small table, and for videos a hook (one big figure or phrase)
and a statement.

An explainer plays in the lesson page from its narration, static/explainers/<course>/<lesson id>.m4a, with the
timings of its scenes and captions, which scripts/visuals/build_audio.py works out and writes back into the file.
One without narration yet isn't shown. scripts/visuals/README.md tells how visuals are written, narrated and checked;
`python -m app.visuals check [course]` checks the files, and the app won't start with one that doesn't fit, which
names the problem, like a course file.
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app import catalog

DATA = Path(__file__).with_name("course_visuals")
STATIC = Path(__file__).resolve().parent.parent / "static"
AUDIO = STATIC / "explainers"
VOICES = DATA / "voices.json"

Tone = Literal["brand", "accent", "good", "bad", "warn", "info", "muted"]
Short = Annotated[str, Field(min_length=1, max_length=60)]


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Panel(Part):
    title: str = Field("", max_length=70)
    note: str = Field("", max_length=240)
    wide: bool = False  # across the infographic's two columns


class Step(Part):
    title: str = Field(min_length=1, max_length=60)
    text: str = Field("", max_length=200)


class Steps(Panel):
    type: Literal["steps"]
    items: list[Step] = Field(min_length=2, max_length=6)


class Side(Part):
    label: str = Field(min_length=1, max_length=48)
    tone: Tone = "brand"
    points: list[Annotated[str, Field(min_length=1, max_length=150)]] = Field(min_length=1, max_length=5)


class Compare(Panel):
    type: Literal["compare"]
    left: Side
    right: Side


class Stat(Part):
    value: str = Field(min_length=1, max_length=16)
    label: str = Field(min_length=1, max_length=90)
    tone: Tone = "brand"


class Stats(Panel):
    type: Literal["stats"]
    items: list[Stat] = Field(min_length=1, max_length=4)


class Key(Part):
    label: str = Field(min_length=1, max_length=28)
    tone: Tone


class Row(Part):
    label: str = Field("", max_length=26)
    cells: list[Annotated[str, Field(min_length=1, max_length=16)]] = Field(min_length=1, max_length=12)
    value: str = Field("", max_length=14)


class Blocks(Panel):
    """Rows of coloured cells: folds of a dataset, layers, time windows, a matrix. Each cell names a key in legend,
    which gives its label and colour."""
    type: Literal["blocks"]
    legend: dict[Annotated[str, Field(min_length=1, max_length=16)], Key] = Field(min_length=1, max_length=5)
    rows: list[Row] = Field(min_length=1, max_length=8)
    show_text: bool = True  # each cell's label written on it

    @model_validator(mode="after")
    def _cells(self) -> Blocks:
        for r in self.rows:
            if bad := [c for c in r.cells if c not in self.legend]:
                raise ValueError(f"blocks: {bad} not in legend {list(self.legend)}")
        return self


class Bar(Part):
    label: str = Field(min_length=1, max_length=44)
    value: float
    display: str = Field("", max_length=16)  # how the value is written; the value itself if empty
    tone: Tone = "brand"


class Bars(Panel):
    type: Literal["bars"]
    items: list[Bar] = Field(min_length=2, max_length=8)
    max: float | None = None  # the full length of a bar; the largest value if not given

    @model_validator(mode="after")
    def _positive(self) -> Bars:
        if any(b.value < 0 for b in self.items) or (self.max is not None and self.max <= 0):
            raise ValueError("bars: values must be 0 or more")
        return self


class Code(Panel):
    type: Literal["code"]
    lang: str = Field("python", max_length=20)
    code: str = Field(min_length=1, max_length=1100)
    highlight: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _fits(self) -> Code:
        lines = self.code.split("\n")
        if len(lines) > 14 or max(map(len, lines)) > 72:
            raise ValueError("code: at most 14 lines of 72 characters")
        if bad := [h for h in self.highlight if h not in self.code]:
            raise ValueError(f"code: highlight {bad} isn't in the code")
        return self


class Item(Part):
    text: str = Field(min_length=1, max_length=170)
    icon: Literal["check", "cross", "warn", "tip", "dot"] = "check"


class Checklist(Panel):
    type: Literal["list"]
    items: list[Item] = Field(min_length=2, max_length=6)


class Definition(Panel):
    type: Literal["definition"]
    term: str = Field(min_length=1, max_length=60)
    text: str = Field(min_length=1, max_length=320)
    example: str = Field("", max_length=220)


class Table(Panel):
    type: Literal["table"]
    columns: list[Annotated[str, Field(min_length=1, max_length=28)]] = Field(min_length=2, max_length=4)
    rows: list[list[Annotated[str, Field(max_length=70)]]] = Field(min_length=2, max_length=6)

    @model_validator(mode="after")
    def _square(self) -> Table:
        if any(len(r) != len(self.columns) for r in self.rows):
            raise ValueError("table: every row needs one cell per column")
        return self


class Hook(Panel):
    """For videos: one big figure or phrase to open with ("95%", "One split can lie")."""
    type: Literal["hook"]
    big: str = Field(min_length=1, max_length=28)
    text: str = Field("", max_length=170)
    tone: Tone = "brand"


class Statement(Panel):
    """For videos: the idea in one sentence, big."""
    type: Literal["statement"]
    text: str = Field(min_length=1, max_length=170)
    sub: str = Field("", max_length=220)


InfoPanel = Annotated[Union[Steps, Compare, Stats, Blocks, Bars, Code, Checklist, Definition, Table], Field(discriminator="type")]
ScenePanel = Annotated[Union[Steps, Compare, Stats, Blocks, Bars, Code, Checklist, Definition, Table, Hook, Statement],
                       Field(discriminator="type")]


class Infographic(Part):
    title: str = Field(min_length=3, max_length=80)
    subtitle: str = Field("", max_length=150)
    panels: list[InfoPanel] = Field(min_length=3, max_length=6)
    takeaway: str = Field("", max_length=170)


class Scene(Part):
    heading: str = Field(min_length=1, max_length=60)  # the chapter it shows ("One split can lie")
    say: str = Field(min_length=20, max_length=480)  # what the instructor says, written to be read aloud
    captions: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(default_factory=list, max_length=6)
    visual: ScenePanel

    @field_validator("say")
    @classmethod
    def _spoken(cls, v: str) -> str:
        if re.search(r"[`_{}\[\]<>#*]|\b\w+\(\)|==", v):
            raise ValueError("say: write it as spoken (no code, brackets or markdown); put code in the visual")
        return v

    @model_validator(mode="after")
    def _captions(self) -> Scene:
        if self.captions and len(self.captions) != len(sentences(self.say)):
            raise ValueError(f"captions: {len(self.captions)} given for {len(sentences(self.say))} sentences")
        return self


class Timing(Part):
    """Worked out by scripts/visuals/build_audio.py from the narration: when each scene starts and how long it lasts,
    the captions, and how long the whole explainer is, in seconds."""
    intro: float
    outro: float
    total: float
    scenes: list[tuple[float, float]]
    cues: list[tuple[float, float, str]]


class Explainer(Part):
    title: str = Field(min_length=3, max_length=60)
    subtitle: str = Field("", max_length=90)
    scenes: list[Scene] = Field(min_length=4, max_length=9)
    timing: Timing | None = None

    @model_validator(mode="after")
    def _timed(self) -> Explainer:
        if self.timing and len(self.timing.scenes) != len(self.scenes):
            raise ValueError("timing: one entry per scene")
        return self


class Clip(Part):
    """A short explainer for one section of a lesson, shown right after it: written by the lesson's instructor."""
    section: str = Field(min_length=1, max_length=160)  # the heading of the section it explains
    title: str = Field(min_length=3, max_length=60)
    subtitle: str = Field("", max_length=90)
    scenes: list[Scene] = Field(min_length=2, max_length=4)


class LessonClips(Part):
    clips: list[Clip] = Field(min_length=1, max_length=2)


class CourseVisuals(Part):
    infographics: dict[str, Infographic] = Field(default_factory=dict)
    explainers: dict[str, Explainer] = Field(default_factory=dict)


def sentences(text: str) -> list[str]:
    """A narration's sentences, for its captions."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(¡¿])", text.strip()) if s.strip()]


def audio_path(course: str, lesson_id: str) -> Path:
    return AUDIO / course / f"{lesson_id}.m4a"


def _check(slug: str, v: CourseVisuals) -> None:
    cat = catalog.data()
    if slug not in cat.by_slug:
        raise ValueError(f"no course {slug}")
    for lid in [*v.infographics, *v.explainers]:
        place = cat.places.get(lid)
        if not place or place.course.slug != slug or not place.n:
            raise ValueError(f"{lid} isn't a lesson of {slug}")


def load_file(path: Path) -> CourseVisuals:
    try:
        v = CourseVisuals.model_validate(json.loads(path.read_text(encoding="utf-8")))
        _check(path.stem, v)
        return v
    except (ValidationError, ValueError) as e:
        raise ValueError(f"app/course_visuals/{path.name}: {e}") from None


@lru_cache(maxsize=1)
def all_visuals() -> dict[str, CourseVisuals]:
    """Every course's visuals, read when first needed (the app asks when it starts)."""
    return {p.stem: load_file(p) for p in sorted(DATA.glob("*.json")) if p.name != VOICES.name}


def for_lesson(lesson_id: str) -> dict:
    """What a lesson shows: its infographic, and its explainer (with its narration, or for the device to read aloud)."""
    place = catalog.data().places.get(lesson_id)
    if not place:
        return {}
    v = all_visuals().get(place.course.slug)
    if not v:
        return {}
    out = {}
    if info := v.infographics.get(lesson_id):
        out["infographic"] = info.model_dump()
    ex = v.explainers.get(lesson_id)
    if ex and ex.timing and audio_path(place.course.slug, lesson_id).exists():
        out["explainer"] = ex.model_dump() | {"audio": f"/static/explainers/{place.course.slug}/{lesson_id}.m4a"}
    elif ex:  # not narrated yet: the learner's device reads it aloud
        out["explainer"] = ex.model_dump(exclude={"timing"}) | {"voice": "device"}
    return out


def module_has_explainer(slug: str, m: int) -> bool:
    """Whether a module already has a reviewed explainer, in any of its lessons."""
    v = all_visuals().get(slug)
    return bool(v) and any(lid.startswith(f"course-{slug}-{m}-") for lid in v.explainers)


def counts() -> dict[str, tuple[int, int]]:
    """For each course: lessons with an infographic, and explainers that can play."""
    out = {}
    for slug, v in all_visuals().items():
        out[slug] = (len(v.infographics), sum(1 for lid, e in v.explainers.items() if e.timing and audio_path(slug, lid).exists()))
    return out


def main(argv: list[str]) -> int:
    if not argv or argv[0] != "check":
        print("python -m app.visuals check [course-slug or path/to/<course-slug>.json ...]", file=sys.stderr)
        return 2
    # A path checks a draft kept elsewhere (named after its course) before it goes into app/course_visuals.
    paths = [Path(s) if s.endswith(".json") else DATA / f"{s}.json" for s in argv[1:]] or [p for p in sorted(DATA.glob("*.json")) if p.name != VOICES.name]
    bad = 0
    for p in paths:
        try:
            v = load_file(p)
        except (ValueError, OSError) as e:
            print(f"✗ {e}")
            bad += 1
            continue
        course = catalog.data().by_slug[p.stem]
        lessons = sum(len(m.lessons) for m in course.modules)
        timed = sum(1 for lid, e in v.explainers.items() if e.timing and audio_path(p.stem, lid).exists())
        print(f"✓ {p.stem}: {len(v.infographics)}/{lessons} infographics, {len(v.explainers)} explainers "
              f"({timed} narrated), {sum(len(s.say) for e in v.explainers.values() for s in e.scenes)} characters to narrate")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
