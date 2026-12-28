"""Writes COURSES.md: every course on AI Every Time with its link, grouped by topic (the catalogue's own subjects,
in its order), then the learning paths. It's a page to share, in the style of "10 AI/ML repos worth saving".

Run from ai-every-time/ after adding or changing a course:

    python scripts/course_list.py            rewrites COURSES.md
    python scripts/course_list.py --check    exits 1 if COURSES.md is out of date (tests/test_course_list.py runs this)

Everything in it comes from app/course_data/ (titles, subtitles, levels, modules, lessons, labs, projects and
tracks.json), so it never drifts from the site; links use the live address, https://www.aieverytime.org.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent.parent  # ai-every-time/
sys.path.insert(0, str(APP))

from app import catalog, paths  # noqa: E402

SITE = "https://www.aieverytime.org"
OUT = APP / "COURSES.md"


def anchor(heading: str) -> str:
    """The id GitHub gives a heading: lower case, punctuation dropped, each space a hyphen."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def course_line(i: int, c: catalog.Course) -> str:
    lessons = sum(len(m.lessons) for m in c.modules)
    labs = sum(1 for m in c.modules if m.lab)
    project = c.kind == "guided-project" and not c.title.lower().startswith("guided project")  # most titles say so
    facts = [c.level.capitalize(), "Guided project" if project else None,
             plural(len(c.modules), "module"), plural(lessons, "lesson"), plural(labs, "lab") if labs else None,
             "capstone project" if c.project else None]
    return (f"{i}. **[{c.title}]({SITE}{paths.course(c.slug)})**\\\n"
            f"   {' · '.join(f for f in facts if f)}\\\n"
            f"   {c.subtitle}")


def render() -> str:
    courses, tracks = catalog.load()
    groups: dict[str, list[catalog.Course]] = {}
    for c in courses:  # already in catalogue order: by subject, then from beginner up
        groups.setdefault(c.category, []).append(c)
    titles = {c.slug: c.title for c in courses}
    with_labs = sum(1 for c in courses if any(m.lab for m in c.modules))
    labs = "every course" if with_labs == len(courses) else f"{with_labs} of them"

    out = [
        f"# {len(courses)} AI and tech courses worth saving",
        "",
        f"Every course on [AI Every Time]({SITE}), grouped by topic, with its link. They're taught by AI Learning "
        f"Companions: lessons in their own voice, a quiz after every module, hands-on labs in {labs}, and a certificate "
        f"when you finish. Courses that build on each other are grouped into {plural(len(tracks), 'learning path')} "
        "at the end.",
        "",
        f"Browse them all at [aieverytime.org/courses]({SITE}/courses).",
        "",
        "## Topics",
        "",
    ]
    out += [f"- [{name}](#{anchor(name)}): {plural(len(cs), 'course')}" for name, cs in groups.items()]
    out.append(f"- [Learning paths](#learning-paths): {len(tracks)}")
    for name, cs in groups.items():
        out += ["", f"## {name}", ""]
        out += [course_line(i, c) for i, c in enumerate(cs, 1)]
    out += ["", "## Learning paths", "",
            "Professional Certificates and Specializations: a few courses taken in order, with a certificate for the "
            "whole path.", ""]
    for i, t in enumerate(tracks, 1):
        out.append(f"{i}. **[{t.title}]({SITE}{paths.track(t.slug)})**\\\n"
                   f"   {t.kind} · {plural(len(t.courses), 'course')}: {', '.join(titles[s] for s in t.courses)}\\\n"
                   f"   {t.subtitle}")
    out += ["", "---", "",
            f"Made from the course files by `scripts/course_list.py`, so it matches the site. {SITE}", ""]
    return "\n".join(out)


def main() -> None:
    text = render()
    if "--check" in sys.argv[1:]:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            sys.exit("COURSES.md is out of date: run python scripts/course_list.py")
        return
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(APP)}")


if __name__ == "__main__":
    main()
