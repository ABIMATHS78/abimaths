"""Course visuals (app/visuals.py): every course's infographics and explainers fit their format, lessons carry them,
and the narration's captions are timed to its pauses (scripts/visuals/build_audio.py)."""
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.test_app import signup

ROOT = Path(__file__).resolve().parent.parent
PILOT = "course-feature-engineering-model-evaluation-3-1"


def test_every_course_visuals_file_fits_and_narrated_explainers_have_their_audio():
    from app import catalog, visuals

    visuals.all_visuals.cache_clear()
    found = visuals.all_visuals()
    assert "feature-engineering-model-evaluation" in found
    for slug, v in found.items():
        for lid, ex in v.explainers.items():
            assert catalog.place(lid).course.slug == slug
            if ex.timing:
                assert visuals.audio_path(slug, lid).exists() and visuals.audio_path(slug, lid).with_suffix(".vtt").exists()
                assert ex.timing.cues and ex.timing.total > ex.timing.scenes[-1][0]


def test_every_explainer_has_a_voice_for_its_instructor():
    from app import catalog, visuals

    voices = json.loads(visuals.VOICES.read_text()) if visuals.VOICES.exists() else {}
    for slug, v in visuals.all_visuals().items():
        for lid in v.explainers:
            place = catalog.place(lid)
            who = place.module.instructor or place.course.instructors[0]
            assert who in voices or not voices, f"{lid}: no voice for {who}"


def test_the_format_turns_away_what_it_cant_show():
    from app.visuals import Code, Explainer, Infographic

    blocks = {"type": "blocks", "legend": {"a": {"label": "A", "tone": "brand"}}, "rows": [{"cells": ["a", "b"]}]}
    with pytest.raises(ValidationError, match="not in legend"):
        Infographic.model_validate({"title": "Folds", "panels": [blocks] * 3})
    with pytest.raises(ValidationError, match="isn't in the code"):
        Code.model_validate({"type": "code", "code": "x = 1", "highlight": ["y"]})
    scene = {"heading": "Code", "say": "Call cross_val_score with cv equal to five.", "visual": {"type": "statement", "text": "Hi"}}
    with pytest.raises(ValidationError, match="as spoken"):
        Explainer.model_validate({"title": "Cross-validation", "scenes": [scene] * 4})


def test_a_lesson_shows_its_infographic_and_explainer(client):
    signup(client)
    client.post("/api/courses/feature-engineering-model-evaluation/enroll")
    lesson = client.get(f"/api/lessons/{PILOT}").json()
    assert lesson["infographic"]["title"] == "k-fold and stratified k-fold" and len(lesson["infographic"]["panels"]) >= 3
    ex = lesson["explainer"]
    assert ex["audio"] == f"/static/explainers/feature-engineering-model-evaluation/{PILOT}.m4a"
    assert len(ex["timing"]["scenes"]) == len(ex["scenes"]) and ex["timing"]["cues"][0][2].startswith("One night")
    assert lesson["teacher"]["signature"].startswith("Pole pole") and lesson["next_title"]
    assert client.get(ex["audio"]).status_code == 200
    other = client.get("/api/lessons/course-feature-engineering-model-evaluation-1-2").json()
    assert "explainer" not in other  # not every lesson has one


def test_captions_snap_to_the_narrations_pauses():
    sys.path.insert(0, str(ROOT / "scripts" / "visuals"))
    import build_audio

    cues = build_audio.scene_cues(["One short sentence.", "And a second, about as long."], 6.0, [2.9, 5.95])
    assert [round(a, 2) for a, _, _ in cues] == [0.0, 2.9] and cues[-1][1] == 6.0
    long = "A " + "very " * 30 + "long sentence, which goes on and on until it has to be shown in parts on screen."
    parts = build_audio.split_long(long)
    assert len(parts) > 1 and all(len(p) <= build_audio.LONGEST_CAPTION for p in parts) and " ".join(parts) == long


def test_figures_brief_lists_the_infographic_panels_and_the_marker():
    """A course lesson with an infographic tells its instructor the figures, to place with [[figure n]]."""
    from app import tutor, visuals
    lesson_id = "course-ccna-exam-prep-2-1"
    info = visuals.for_lesson(lesson_id)["infographic"]
    brief = tutor.figures_brief(lesson_id)
    assert "[[figure n]]" in brief and "Check yourself" in brief
    for i, p in enumerate(info["panels"], 1):
        assert f"{i}. {p['title']}" in brief
    assert tutor.figures_brief("no-such-lesson") == ""


def test_the_lesson_page_places_figures_between_paragraphs():
    """The page draws each panel as a figure and replaces the instructor's markers (static/app.js, visuals.js)."""
    from pathlib import Path
    js = (Path(__file__).resolve().parent.parent / "static")
    assert "function placeFigures" in (js / "app.js").read_text()
    assert "function figure(" in (js / "visuals.js").read_text()


def test_figures_added_to_a_lesson_already_opened_and_reading_is_recorded(client):
    """A learner who opened a lesson before its figures existed is told about them once; how far they read
    only goes up; someone opening it for the first time isn't told anything is new."""
    from app import db

    signup(client)
    client.post("/api/courses/feature-engineering-model-evaluation/enroll")
    first = client.get(f"/api/lessons/{PILOT}").json()
    assert first["reading"] == {"read_to": -1, "completed": False, "figures_added": False}
    assert client.post(f"/api/lessons/{PILOT}/reading", json={"read_to": 2}).status_code == 204
    client.post(f"/api/lessons/{PILOT}/reading", json={"read_to": 1})
    assert client.get(f"/api/lessons/{PILOT}").json()["reading"]["read_to"] == 2
    # As if they'd opened it before its figures were added.
    with db.connect() as conn:
        conn.execute("UPDATE lesson_progress SET figures_seen_at = NULL WHERE lesson_id = ?", (PILOT,))
    assert client.get(f"/api/lessons/{PILOT}").json()["reading"]["figures_added"] is True
    assert client.post(f"/api/lessons/{PILOT}/figures-seen").status_code == 204
    assert client.get(f"/api/lessons/{PILOT}").json()["reading"]["figures_added"] is False
    # A lesson written with the instructor's figure markers isn't "added to".
    with db.connect() as conn:
        conn.execute("UPDATE lesson_progress SET figures_seen_at = NULL WHERE lesson_id = ?", (PILOT,))
        conn.execute("UPDATE lesson_content SET body = body || '\n\n[[figure 1]]' WHERE lesson_id = ?", (PILOT,))
    assert client.get(f"/api/lessons/{PILOT}").json()["reading"]["figures_added"] is False
    assert client.post(f"/api/lessons/{PILOT}/reading", json={"read_to": 500}).status_code == 422
