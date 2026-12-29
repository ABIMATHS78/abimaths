"""GIF copies of the guides' motion graphics, for admins to download (to post them where a WebP won't go).

A guide's motion graphic is an animated WebP in static/guides/<name>.webp (scripts/guides/render.py makes them). An
admin downloads it as a GIF from /api/staff/guide-graphics/<name>.gif (app/staff.py); a guide's page shows them a small
download button on the graphic (the `gif` in each post, app/content.py). The GIF is made the first time it's asked
for, with the WebP's frames and timing, and kept beside the database in guide-gifs/, named after the WebP's size and
time, so a new render of the graphic makes a new GIF. Still graphics have no GIF.
"""

from __future__ import annotations

import functools
import os
import re
import threading
from pathlib import Path

from PIL import GifImagePlugin, Image, ImageChops

from app.config import settings

GRAPHICS = Path(__file__).resolve().parent.parent / "static" / "guides"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
_making = threading.Lock()  # one GIF made at a time: each takes a second or two and some memory


def _animated(path: Path) -> bool:
    """Whether a WebP is animated: its extended header (VP8X) has the animation flag."""
    try:
        with path.open("rb") as f:
            head = f.read(21)
    except OSError:
        return False
    return len(head) == 21 and head[:4] == b"RIFF" and head[8:16] == b"WEBPVP8X" and bool(head[20] & 0x02)


@functools.cache
def motion_names() -> frozenset[str]:
    """The names of the guides' graphics that move. Read once: graphics only change with a deploy."""
    if not GRAPHICS.is_dir():
        return frozenset()
    return frozenset(p.stem for p in GRAPHICS.glob("*.webp") if NAME.fullmatch(p.stem) and _animated(p))


def gif_address(graphic: str | None) -> str | None:
    """Where an admin downloads a post's graphic as a GIF, if it's one of the motion graphics."""
    m = re.fullmatch(r"/static/guides/([a-z0-9-]+)\.webp", graphic or "")
    return f"/api/staff/guide-graphics/{m[1]}.gif" if m and m[1] in motion_names() else None


def folder() -> Path:
    return Path(settings.database_path).resolve().parent / "guide-gifs"


def gif(name: str) -> Path | None:
    """The GIF of the motion graphic called `name`, made now if it hasn't been yet; None if there's no such graphic."""
    if not NAME.fullmatch(name) or name not in motion_names():
        return None
    src = GRAPHICS / f"{name}.webp"
    stat = src.stat()
    out = folder() / f"{name}-{stat.st_size}-{stat.st_mtime_ns}.gif"
    if out.exists():
        return out
    with _making:
        if out.exists():  # made while this request waited
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        for old in out.parent.glob(f"{name}-*.gif"):  # from an earlier render of this graphic (not another's)
            if re.fullmatch(rf"{re.escape(name)}-\d+-\d+\.gif", old.name):
                old.unlink(missing_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.part")
        make(src, tmp)
        os.replace(tmp, out)
    return out


def make(src: Path, out: Path) -> None:
    """Writes the animated WebP at `src` as an animated GIF at `out`: the same frames and timing, looping.

    A GIF has at most 256 colours. They're taken from the finished infographic (the last frame), which holds nearly
    every colour the animation uses, and every frame is mapped to them without dithering, so flat panels stay flat
    and text stays crisp. The GIF is written a frame at a time, each as only the part that changed (a frame that
    changes nothing adds its time to the one before), so only two frames are held at once: the server is small."""
    with Image.open(src) as im, out.open("wb") as f:
        im.seek(getattr(im, "n_frames", 1) - 1)
        palette = im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        header, _ = GifImagePlugin.getheader(palette, info={"loop": 0})
        f.write(b"".join(header))
        shown = written = 0  # milliseconds of animation so far, and written so far (a GIF counts hundredths)
        before = pending = None  # the last frame, and the changed part waiting for its time

        def flush() -> None:
            nonlocal written
            part, at = pending
            hundredths = max(2, round((shown - written) / 10))
            written += hundredths * 10
            f.write(b"".join(GifImagePlugin.getdata(part, at, duration=hundredths * 10, disposal=1)))

        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            im.load()  # a frame's duration is known once it's loaded
            frame = im.convert("RGB")
            box = (0, 0, *frame.size) if before is None else ImageChops.difference(frame, before).getbbox()
            if box is not None:
                if pending:
                    flush()
                pending = (frame.crop(box).quantize(palette=palette, dither=Image.Dither.NONE), box[:2])
                before = frame
            shown += int(im.info.get("duration") or 80)
        flush()
        f.write(b";")  # the end of the GIF
