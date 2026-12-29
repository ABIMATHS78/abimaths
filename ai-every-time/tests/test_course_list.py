"""COURSES.md, the shareable list of every course and learning path, matches app/course_data/."""

import importlib.util
from pathlib import Path

APP = Path(__file__).resolve().parent.parent


def test_the_course_list_is_up_to_date():
    spec = importlib.util.spec_from_file_location("course_list", APP / "scripts" / "course_list.py")
    course_list = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course_list)
    assert (APP / "COURSES.md").read_text(encoding="utf-8") == course_list.render(), \
        "COURSES.md is out of date with app/course_data/: run python scripts/course_list.py"
