"""Explainer narration with ElevenLabs, on the server and by itself.

An explainer the learner's device has been reading aloud is narrated in its instructor's ElevenLabs voice the first
time it's shown: one request per scene, built into one audio track with the timings the player follows (a silent
title card, the scenes with a short pause between them, then the end card), kept on the data disk, and played from
then on in place of the device voice. Nobody has to approve anything; what limits it is:

- ELEVENLABS_API_KEY, set in the host's environment (Render's Environment page). Without it, the device voice stays.
- AIET_NARRATION_MONTHLY_CHARACTERS: the most characters of narration sent to ElevenLabs in a calendar month (UTC),
  which is what ElevenLabs charges for. 0 turns narration off. Once reached, explainers keep the device voice until
  the next month.
- Each explainer is narrated once. A request that fails is not repeated (each is charged); its clips that did
  arrive are kept, so building the track again costs nothing.
- Only instructors with a voice in app/course_visuals/voices.json are narrated; a companion a learner designed
  keeps the device voice.

The track is built with ffmpeg (installed in the Docker image); scripts/visuals/build_audio.py uses the same code
for the explainers narrated by hand.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import httpx

from app import db, visuals
from app.config import settings

log = logging.getLogger(__name__)

API = "https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128"
INTRO, GAP, OUTRO = 3.0, 0.6, 3.8
CLIP_INTRO, CLIP_OUTRO = 1.2, 1.6
LONGEST_CAPTION = 130  # characters on screen at once; a longer sentence is shown in two parts
AT_ONCE = 2  # explainers narrated at the same time

_background: set[asyncio.Task] = set()
_gate: asyncio.Semaphore | None = None


def api_key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


def monthly_characters() -> int:
    try:
        return int(os.environ.get("AIET_NARRATION_MONTHLY_CHARACTERS", "100000"))
    except ValueError:
        return 0


def model() -> str:
    return os.environ.get("AIET_ELEVENLABS_MODEL", "").strip() or "eleven_v4"


def folder() -> Path:
    """Where narrated tracks (and the clips they're built from) are kept: beside the database, on the data disk."""
    return Path(settings.database_path).resolve().parent / "explainers"


def track(owner: str, lesson_id: str) -> Path:
    return folder() / owner / f"{lesson_id}.m4a"


def clips(owner: str, lesson_id: str) -> Path:
    return folder() / "clips" / owner / lesson_id


@lru_cache(maxsize=1)
def voices() -> dict:
    return json.loads((visuals.DATA / "voices.json").read_text(encoding="utf-8"))


def voice_for(slug: str | None) -> str | None:
    """An instructor's ElevenLabs voice, by their companion's slug."""
    return (voices().get(slug or "") or {}).get("voice_id")


def fingerprint(spec: dict) -> str:
    """What the narration depends on: what's said, and the captions shown with it."""
    said = [[s["say"], s.get("captions") or []] for s in spec["scenes"]]
    return hashlib.sha256(json.dumps(said, ensure_ascii=False).encode()).hexdigest()[:16]


def characters(spec: dict) -> int:
    return sum(len(s["say"]) for s in spec["scenes"])


def used_this_month() -> int:
    start = datetime.now(timezone.utc).strftime("%Y-%m-01")
    with db.connect() as conn:
        return conn.execute("SELECT COALESCE(SUM(characters), 0) FROM explainer_audio WHERE charged_at >= ?", (start,)).fetchone()[0]


# ------------------------------------------------------------------ what the page plays


def narrated(owner: str, lesson_id: str, spec: dict, voice_id: str | None) -> dict:
    """The explainer as the page should play it: with its narration if it has been narrated, else for the device
    to read aloud, starting its narration in the background when it can be narrated."""
    fp = fingerprint(spec)
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM explainer_audio WHERE owner = ? AND lesson_id = ?", (owner, lesson_id)).fetchone()
    if row and row["fingerprint"] == fp and row["status"] == "done" and track(owner, lesson_id).exists():
        out = {k: v for k, v in spec.items() if k != "voice"}
        return out | {"audio": f"/api/explainer-audio/{owner}/{lesson_id}.m4a", "timing": json.loads(row["timing"])}
    if voice_id and api_key() and shutil.which("ffmpeg"):
        _start(owner, lesson_id, spec, voice_id, fp, row)
    return spec | {"voice": "device"}


def _start(owner: str, lesson_id: str, spec: dict, voice_id: str, fp: str, row) -> None:
    if row and row["fingerprint"] == fp:
        # Narrated, being narrated, or failed. A failed one is built again only if all its clips arrived (free).
        have = all((clips(owner, lesson_id) / f"s{i}.mp3").exists() for i in range(1, len(spec["scenes"]) + 1))
        if row["status"] != "failed" or not have:
            return
        cost = 0
    else:
        cost = characters(spec)
        if used_this_month() + cost > monthly_characters():
            return
        shutil.rmtree(clips(owner, lesson_id), ignore_errors=True)  # the explainer changed: its old clips don't fit
    with db.connect() as conn:
        if row:
            charge = (", characters = ?, charged_at = ?", (cost, db.now())) if cost else ("", ())
            done = conn.execute(f"UPDATE explainer_audio SET status = 'working', fingerprint = ?{charge[0]} "
                                "WHERE owner = ? AND lesson_id = ? AND status = ?",
                                (fp, *charge[1], owner, lesson_id, row["status"])).rowcount
        else:
            done = conn.execute("INSERT OR IGNORE INTO explainer_audio (owner, lesson_id, status, fingerprint, characters, charged_at) "
                                "VALUES (?, ?, 'working', ?, ?, ?)", (owner, lesson_id, fp, cost, db.now())).rowcount
    if not done:
        return  # another request started it
    try:
        task = asyncio.get_running_loop().create_task(narrate(owner, lesson_id, spec, voice_id))
    except RuntimeError:  # no event loop to run it in: leave it for the next time it's shown, as it was
        with db.connect() as conn:
            if row:
                conn.execute("UPDATE explainer_audio SET status = ?, fingerprint = ?, characters = ?, charged_at = ? "
                             "WHERE owner = ? AND lesson_id = ?", (row["status"], row["fingerprint"], row["characters"],
                                                                   row["charged_at"], owner, lesson_id))
            else:
                conn.execute("DELETE FROM explainer_audio WHERE owner = ? AND lesson_id = ?", (owner, lesson_id))
        return
    _background.add(task)
    task.add_done_callback(_background.discard)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(120, connect=15))


async def narrate(owner: str, lesson_id: str, spec: dict, voice_id: str) -> None:
    """Narrate each scene that has no clip yet, then build the track. Each request is made once."""
    global _gate
    _gate = _gate or asyncio.Semaphore(AT_ONCE)
    where = clips(owner, lesson_id)
    status, timing = "failed", None
    async with _gate:
        try:
            where.mkdir(parents=True, exist_ok=True)
            async with _client() as client:
                for i, scene in enumerate(spec["scenes"], 1):
                    clip = where / f"s{i}.mp3"
                    if clip.exists():
                        continue
                    r = await client.post(API.format(voice=voice_id), headers={"xi-api-key": api_key()},
                                          json={"text": scene["say"], "model_id": model()})
                    if r.status_code != 200:
                        raise RuntimeError(f"ElevenLabs answered {r.status_code}: {r.text[:200]}")
                    clip.write_bytes(r.content)
            files = [where / f"s{i}.mp3" for i in range(1, len(spec["scenes"]) + 1)]
            cards = (CLIP_INTRO, CLIP_OUTRO) if "section" in spec else (INTRO, OUTRO)  # a lesson's short clip: quick cards
            timing = await asyncio.to_thread(build_track, spec["scenes"], files, track(owner, lesson_id), *cards)
            status = "done"
        except Exception as e:  # noqa: BLE001 - kept to the log; the device voice carries on
            log.warning("Narrating the explainer for %s (%s) failed: %s", lesson_id, owner, e)
    with db.connect() as conn:
        conn.execute("UPDATE explainer_audio SET status = ?, timing = ? WHERE owner = ? AND lesson_id = ?",
                     (status, json.dumps(timing) if timing else None, owner, lesson_id))


# ------------------------------------------------------------------ building the track (also for build_audio.py)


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


def _field(scene, name):
    return scene[name] if isinstance(scene, dict) else getattr(scene, name)


def build_track(scenes, files: list[Path], out: Path, intro: float = INTRO, outro: float = OUTRO) -> dict:
    """One clip per scene (in order) into the track at `out` (.m4a, at an even loudness), its captions beside it
    (.vtt), and the timings the player follows."""
    durs = [duration(f) for f in files]
    starts, t = [], intro
    for d in durs:
        starts.append(t)
        t += d + GAP
    total = round(t - GAP + outro, 3)
    cues = []
    for i, (scene, start, d) in enumerate(zip(scenes, starts, durs)):
        said = _field(scene, "captions") or visuals.sentences(_field(scene, "say"))
        parts = [p for s in said for p in split_long(s)]
        cues += [(round(start + a, 3), round(start + b - 0.05, 3), text) for a, b, text in scene_cues(parts, d, pauses(files[i]))]
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = [x for f in files for x in ("-i", str(f))]
    mix = ";".join(f"[{i}]adelay={int(s * 1000)}|{int(s * 1000)}[a{i}]" for i, s in enumerate(starts))
    mix += ";" + "".join(f"[a{i}]" for i in range(len(files))) + f"amix=inputs={len(files)}:normalize=0,apad,atrim=0:{total},"
    mix += "loudnorm=I=-16:TP=-1.5:LRA=11,aformat=channel_layouts=mono[out]"
    part = out.with_suffix(".part.m4a")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", mix, "-map", "[out]", "-ar", "44100",
                    "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(part)], check=True)
    part.replace(out)
    out.with_suffix(".vtt").write_text(vtt(cues), encoding="utf-8")
    return {"intro": intro, "outro": outro, "total": total, "scenes": [[round(s, 3), round(d, 3)] for s, d in zip(starts, durs)],
            "cues": [list(c) for c in cues]}
