"""Admins download the guides' motion graphics as animated GIFs (app/guide_gifs.py, /api/staff/guide-graphics/)."""

from PIL import Image

from tests.test_app import signup
from tests.test_community import as_user
from tests.test_guides import APP_DIR, every_guide, guide, load, two_starters, write
from tests.test_staff import admin_email  # noqa: F401  (a fixture)

NAME = "catch-ai-hallucinations"  # one of the companions' guides with a motion graphic
URL = f"/api/staff/guide-graphics/{NAME}.gif"


def frames_and_time(path):
    with Image.open(path) as im:
        total = 0
        for i in range(im.n_frames):
            im.seek(i)
            im.load()
            total += im.info.get("duration") or 0
        return im.n_frames, total, im.info.get("loop")


def test_the_motion_graphics_are_the_animated_ones():
    from app import guide_gifs

    names = guide_gifs.motion_names()
    assert NAME in names and len(names) >= 40
    stills = [p.stem for p in guide_gifs.GRAPHICS.glob("*.webp") if p.stem not in names]
    assert stills, "the site's own guides have still graphics"
    with Image.open(guide_gifs.GRAPHICS / f"{stills[0]}.webp") as im:
        assert not getattr(im, "is_animated", False)
    assert guide_gifs.gif_address(f"/static/guides/{NAME}.webp") == URL
    assert guide_gifs.gif_address(f"/static/guides/{stills[0]}.webp") is None
    assert guide_gifs.gif_address(None) is None and guide_gifs.gif_address("https://example.com/a.webp") is None


def test_only_an_admin_downloads_a_motion_graphic_as_a_gif(client, admin_email, tmp_path):  # noqa: F811
    from app import guide_gifs

    assert client.get(URL).status_code == 401
    signup(client)
    assert client.get(URL).status_code == 403
    as_user(client, admin_email, "Boss")
    r = client.get(URL)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/gif"
    assert r.headers["content-disposition"] == f'attachment; filename="{NAME}.gif"'
    gif = tmp_path / "got.gif"
    gif.write_bytes(r.content)
    frames, ms, loop = frames_and_time(gif)
    want_frames, want_ms, _ = frames_and_time(guide_gifs.GRAPHICS / f"{NAME}.webp")
    assert frames == want_frames and loop == 0
    assert abs(ms - want_ms) <= 10  # a GIF counts time in hundredths of a second
    # Made once and kept: asking again sends the same file.
    kept = list(guide_gifs.folder().glob("*.gif"))
    assert len(kept) == 1 and client.get(URL).content == r.content


def test_a_still_graphic_or_an_unknown_name_has_no_gif(client, admin_email):  # noqa: F811
    from app import guide_gifs

    as_user(client, admin_email, "Boss")
    still = next(p.stem for p in guide_gifs.GRAPHICS.glob("*.webp") if p.stem not in guide_gifs.motion_names())
    for name in (still, "no-such-graphic", "..", "Catch-AI-Hallucinations"):
        assert client.get(f"/api/staff/guide-graphics/{name}.gif").status_code == 404, name
    assert client.get("/api/staff/guide-graphics/..%2F..%2Fai_every_time.gif").status_code in (404, 422)


def test_each_guide_says_whether_its_graphic_has_a_gif(client, tmp_path, monkeypatch):
    from app import guides

    a, _ = two_starters()
    path = tmp_path / "guides.json.gz"
    write(path, [guide("61", a.slug, "2026-09-01T10:00:00Z")])
    load(monkeypatch, path, images=guides.IMAGES, written=APP_DIR / "guide_data")
    signup(client)
    listed = {g["title"]: g for g in every_guide(client)}
    moving = next(g for t, g in listed.items() if t.startswith("Why AI Makes Things Up"))
    assert moving["gif"] == URL
    assert listed["Guide 61"]["gif"] is None
    assert client.get(f"/api/posts/{moving['id']}").json()["gif"] == URL
