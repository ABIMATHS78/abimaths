"""Helpers for narrating a course's explainers with the ElevenLabs connector (see README.md, "Narrating").

    python scripts/visuals/narrate.py plan <course-slug>
        What's left to narrate: for each explainer without its audio, the lesson id, the instructor's voice_id and each
        scene's number and text, leaving out scenes whose clip is already downloaded (so an interrupted run carries on
        without paying for a scene twice). JSON on stdout.

    python scripts/visuals/narrate.py fetch <course-slug> <lesson id> <scene>=<content_url> ...
        Downloads each generated clip to scripts/visuals/clips/<course-slug>/<lesson id>/s<scene>.mp3 and checks it's
        audio. Then build_audio.py makes the explainer's track once every scene has its clip.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app import catalog  # noqa: E402
from app.visuals import DATA, VOICES, audio_path, load_file  # noqa: E402

CLIPS = Path(__file__).with_name("clips")


def plan(slug: str) -> list[dict]:
    voices = json.loads(VOICES.read_text())
    places = catalog.data().places
    todo = []
    for lid, ex in load_file(DATA / f"{slug}.json").explainers.items():
        if ex.timing and audio_path(slug, lid).exists():
            continue
        place = places[lid]
        who = place.module.instructor or place.course.instructors[0]
        scenes = [{"n": i, "say": sc.say} for i, sc in enumerate(ex.scenes, 1) if not (CLIPS / slug / lid / f"s{i}.mp3").exists()]
        todo.append({"lesson": lid, "instructor": who, "voice_id": voices[who]["voice_id"], "voice": voices[who]["name"],
                     "scenes_total": len(ex.scenes), "scenes": scenes})
    return todo


def fetch(slug: str, lid: str, pairs: list[str]) -> None:
    folder = CLIPS / slug / lid
    folder.mkdir(parents=True, exist_ok=True)
    for pair in pairs:
        n, url = pair.split("=", 1)
        out = folder / f"s{int(n)}.mp3"
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(out), url], check=True)
        kind = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                              capture_output=True, text=True)
        if kind.returncode or not kind.stdout.strip():
            out.unlink()
            raise SystemExit(f"{out.name}: not audio")
        print(f"{out.relative_to(ROOT)}: {float(kind.stdout):.1f}s")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "plan":
        print(json.dumps(plan(sys.argv[2]), indent=1, ensure_ascii=False))
    elif len(sys.argv) >= 5 and sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        raise SystemExit(__doc__)
