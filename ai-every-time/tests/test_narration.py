"""Explainers narrated on the server with ElevenLabs, by themselves (app/narration.py)."""
import asyncio
import json
import shutil
import subprocess

import httpx
import pytest

from tests.test_app import signup

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

LID = "course-computer-vision-cnns-1-1"
SPEC = {"title": "Images as tensors", "subtitle": "", "scenes": [
    {"heading": f"Part {i}", "say": f"This is scene number {i}. It has two sentences.", "captions": [],
     "visual": {"type": "statement", "text": f"Scene {i}"}} for i in range(1, 5)]}


@pytest.fixture()
def eleven(client, tmp_path, monkeypatch):
    """A stand-in for ElevenLabs that answers each request with a short tone, keeping what it was asked."""
    from app import narration

    tone = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5", "-ar", "44100",
                    "-b:a", "128k", str(tone)], check=True)
    calls, fail = [], set()

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content) | {"key": request.headers["xi-api-key"], "url": str(request.url)})
        return httpx.Response(500, text="boom") if len(calls) in fail else httpx.Response(200, content=tone.read_bytes())

    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(narration, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(narration, "_gate", None)
    return calls, fail


def show(spec=SPEC, owner="course", voice="voice-1"):
    """Show the explainer as a page would, then let any narration it started finish."""
    from app import narration

    async def go():
        out = narration.narrated(owner, LID, spec, voice)
        await asyncio.gather(*list(narration._background))
        return out

    return asyncio.run(go())


def test_an_explainer_is_narrated_once_by_itself_then_played_with_its_narration(client, eleven):
    calls, _ = eleven
    first = show()
    assert first["voice"] == "device" and "audio" not in first  # the device reads it while it's narrated
    assert [c["text"] for c in calls] == [s["say"] for s in SPEC["scenes"]]
    assert calls[0]["key"] == "test-key" and calls[0]["model_id"] == "eleven_v4" and "/voice-1?" in calls[0]["url"]
    after = show()
    assert after["audio"] == f"/api/explainer-audio/course/{LID}.m4a" and "voice" not in after
    t = after["timing"]
    assert len(t["scenes"]) == 4 and t["scenes"][0][0] == 3.0 and t["total"] > 4 * 1.5
    assert len(t["cues"]) == 8 and t["cues"][0][2] == "This is scene number 1."
    assert len(calls) == 4  # never asked again
    signup(client)
    got = client.get(after["audio"])
    assert got.status_code == 200 and got.headers["content-type"] == "audio/mp4" and len(got.content) > 1000
    assert client.get("/api/explainer-audio/..%2Fx/" + LID + ".m4a").status_code == 404


def test_no_key_no_voice_or_no_budget_keeps_the_device_voice(client, eleven, monkeypatch):
    from app import narration

    calls, _ = eleven
    assert show(voice=None)["voice"] == "device"
    monkeypatch.setenv("AIET_NARRATION_MONTHLY_CHARACTERS", str(narration.characters(SPEC) - 1))
    assert show()["voice"] == "device"
    monkeypatch.setenv("AIET_NARRATION_MONTHLY_CHARACTERS", "100000")
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    assert show()["voice"] == "device" and calls == []


def test_a_failed_narration_is_not_paid_for_twice(client, eleven):
    from app import db, narration

    calls, fail = eleven
    fail.add(2)
    assert show()["voice"] == "device" and len(calls) == 2
    with db.connect() as conn:
        assert conn.execute("SELECT status FROM explainer_audio").fetchone()[0] == "failed"
    assert show()["voice"] == "device" and len(calls) == 2  # not asked again
    assert narration.used_this_month() == narration.characters(SPEC)
    # Changed explainers are narrated afresh.
    changed = json.loads(json.dumps(SPEC))
    changed["scenes"][0]["say"] = "A different first scene. It is new."
    show(changed)
    assert len(calls) == 6 and show(changed)["audio"]


def test_opening_a_lesson_narrates_its_reviewed_explainer_in_its_instructors_voice(client, eleven):
    import time

    from app import catalog, narration
    from tests.test_learning import onboard

    calls, _ = eleven
    onboard(client)
    client.post("/api/courses/ccna-exam-prep/enroll")
    lid = "course-ccna-exam-prep-1-3"
    assert client.get(f"/api/lessons/{lid}").json()["explainer"]["voice"] == "device"
    for _ in range(100):
        if (ex := client.get(f"/api/lessons/{lid}").json()["explainer"]).get("audio"):
            break
        time.sleep(0.1)
    assert ex["audio"] == f"/api/explainer-audio/course/{lid}.m4a" and client.get(ex["audio"]).status_code == 200
    voice = narration.voice_for(catalog.instructor_for(lid))
    assert voice and all(f"/{voice}?" in c["url"] for c in calls)


def test_a_lessons_short_clip_is_narrated_with_quick_cards(client, eleven):
    clip = {"section": "Projects", "title": "Projects step by step", "subtitle": "", "scenes": SPEC["scenes"][:2]}
    show(clip, owner="7")
    t = show(clip, owner="7")["timing"]
    assert t["intro"] == 1.2 and t["outro"] == 1.6 and t["scenes"][0][0] == 1.2
