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
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.visuals import DATA, CourseVisuals, audio_path, sentences  # noqa: E402

CLIPS = Path(__file__).with_name("clips")
INTRO, GAP, OUTRO = 3.0, 0.6, 3.8
LONGEST_CAPTION = 130  # characters on screen at once; a longer sentence is shown in two parts


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def pauses(path: Path) -> list[float]:
    """The middle of each pause in a clip, in seconds."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "silencedetect=noise=-35dB:d=0.18", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return [(a + b) / 2 for a, b in zip(starts, ends)]


def split_long(text: str) -> list[str]:
    if len(text) <= LONGEST_CAPTION:
        return [text]
    mid = len(text) // 2
    cuts = [m.end() for m in re.finditer(r"[,;:]\s|\s(?:and|but|so|which|because)\s", text)]
    cut = min(cuts, key=lambda c: abs(c - mid)) if cuts else text.rfind(" ", 0, mid) + 1
    return [p for part in (text[:cut].strip(), text[cut:].strip()) for p in split_long(part)]


def scene_cues(text_parts: list[str], dur: float, gaps: list[float]) -> list[tuple[float, float, str]]:
    """Captions for one scene, as (start, end, text) within it: each boundary where the words say it should be,
    moved to the nearest pause."""
    total = sum(len(t) for t in text_parts) or 1
    bounds, run, last = [0.0], 0, 0.0
    for t in text_parts[:-1]:
        run += len(t)
        guess = dur * run / total
        near = [g for g in gaps if last + 0.4 < g < dur - 0.4 and abs(g - guess) < 1.5]
        b = min(near, key=lambda g: abs(g - guess)) if near else guess
        bounds.append(max(b, last + 0.4))
        last = bounds[-1]
    bounds.append(dur)
    return [(bounds[i], bounds[i + 1], t) for i, t in enumerate(text_parts)]


def vtt(cues) -> str:
    def ts(x: float) -> str:
        return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:06.3f}"
    return "WEBVTT\n\n" + "\n\n".join(f"{i}\n{ts(a)} --> {ts(b)}\n{t}" for i, (a, b, t) in enumerate(cues, 1)) + "\n"


def build(course: str, lesson_id: str, ex, clips: Path) -> dict:
    files = [clips / f"s{i}.mp3" for i in range(1, len(ex.scenes) + 1)]
    durs = [duration(f) for f in files]
    starts, t = [], INTRO
    for d in durs:
        starts.append(t)
        t += d + GAP
    total = round(t - GAP + OUTRO, 3)
    cues = []
    for i, (scene, start, d) in enumerate(zip(ex.scenes, starts, durs)):
        said = scene.captions or sentences(scene.say)
        parts = [p for s in said for p in split_long(s)]
        cues += [(round(start + a, 3), round(start + b - 0.05, 3), text) for a, b, text in scene_cues(parts, d, pauses(files[i]))]
    out = audio_path(course, lesson_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = [x for f in files for x in ("-i", str(f))]
    mix = ";".join(f"[{i}]adelay={int(s * 1000)}|{int(s * 1000)}[a{i}]" for i, s in enumerate(starts))
    mix += ";" + "".join(f"[a{i}]" for i in range(len(files))) + f"amix=inputs={len(files)}:normalize=0,apad,atrim=0:{total},"
    mix += "loudnorm=I=-16:TP=-1.5:LRA=11,aformat=channel_layouts=mono[out]"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", mix, "-map", "[out]", "-ar", "44100",
                    "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(out)], check=True)
    out.with_suffix(".vtt").write_text(vtt(cues), encoding="utf-8")
    return {"intro": INTRO, "outro": OUTRO, "total": total, "scenes": [[round(s, 3), round(d, 3)] for s, d in zip(starts, durs)],
            "cues": [list(c) for c in cues]}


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
