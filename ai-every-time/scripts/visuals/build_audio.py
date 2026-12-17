"""Turn an explainer's narration clips into what the site plays: one audio track and the timings of its scenes and captions.

    python scripts/visuals/build_audio.py <course-slug> [<lesson id> ...]

For each explainer in app/course_visuals/<course-slug>.json whose clips are all in
scripts/visuals/clips/<course-slug>/<lesson id>/ (s1.mp3, s2.mp3, … one per scene, as ElevenLabs gives them), this
writes static/explainers/<course-slug>/<lesson id>.m4a (a silent title card, the scenes with a short pause between them,
then the end card, at an even loudness) and its captions as .vtt beside it, and puts the timings into the explainer in
the course's visuals file. Each caption is a sentence of the narration (or the scene's captions, where it has them),
timed to the pause before it: the narration's pauses are found with ffmpeg and matched to where the sentences should
fall. Needs ffmpeg.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.narration import build_track  # noqa: E402  (the server narrates with the same code)
from app.visuals import DATA, CourseVisuals, audio_path  # noqa: E402

CLIPS = Path(__file__).with_name("clips")


def build(course: str, lesson_id: str, ex, clips: Path) -> dict:
    files = [clips / f"s{i}.mp3" for i in range(1, len(ex.scenes) + 1)]
    return build_track(ex.scenes, files, audio_path(course, lesson_id))


def main(argv: list[str]) -> int:
    if not argv:
        sys.exit(__doc__)
    course, wanted = argv[0], set(argv[1:])
    path = DATA / f"{course}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    v = CourseVisuals.model_validate(raw)
    built = 0
    for lid, ex in v.explainers.items():
        clips = CLIPS / course / lid
        if (wanted and lid not in wanted) or not all((clips / f"s{i}.mp3").exists() for i in range(1, len(ex.scenes) + 1)):
            continue
        raw["explainers"][lid]["timing"] = build(course, lid, ex, clips)
        built += 1
        print(f"built {lid}: {raw['explainers'][lid]['timing']['total']:.1f}s")
    path.write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    CourseVisuals.model_validate(raw)
    print(f"{built} explainers built for {course}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
