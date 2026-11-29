"""Render the O-ring motion graphic with the engine's recorder.

Run from linkedin-engine/:
    python posts/2026-11-28-developer-o-rings/motion/render_motion.py            # cover PNG + MP4 + GIF preview
    python posts/2026-11-28-developer-o-rings/motion/render_motion.py --stills 2,9,17   # check single frames

Files land in output/2026-11-28-developer-o-rings/ (not kept in Git):
    oring-motion.mp4        1080 x 1350, 30 fps, H.264: the file to upload to LinkedIn
    oring-motion-cover.png  2160 x 2700 thumbnail (LinkedIn lets you pick a video thumbnail)
    oring-motion.gif        small looping preview
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ENGINE))

from lpe.render import Renderer, _ffmpeg, _font_faces, encode_mp4  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ENGINE / "output" / "2026-11-28-developer-o-rings"
WIDTH, HEIGHT, FPS = 1080, 1350, 30
COVER_TIME = 9.0


def build_page() -> Path:
    html = (HERE / "oring-motion.html").read_text(encoding="utf-8").replace("/*FONT_FACES*/", _font_faces())
    OUT.mkdir(parents=True, exist_ok=True)
    page = OUT / "oring-motion.page.html"
    page.write_text(html, encoding="utf-8")
    return page


def open_page(renderer: Renderer, page: Path, scale: float, cover: bool = False):
    tab = renderer.browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=scale)
    tab.goto(page.resolve().as_uri() + ("#cover" if cover else ""))
    tab.wait_for_function("window.__ready === true", timeout=60_000)
    return tab


def main(argv: list[str]) -> int:
    page = build_page()
    with Renderer() as renderer:
        if "--stills" in argv:
            times = [float(x) for x in argv[argv.index("--stills") + 1].split(",")]
            folder = Path(argv[argv.index("--out") + 1]) if "--out" in argv else OUT / "stills"
            folder.mkdir(parents=True, exist_ok=True)
            tab = open_page(renderer, page, 1)
            for t in times:
                tab.evaluate("t => window.__seek(t)", t)
                tab.screenshot(path=str(folder / f"t{t:05.2f}.png"))
            tab.close()
            print(f"{len(times)} stills in {folder}")
            return 0

        tab = open_page(renderer, page, 2, cover=True)
        tab.evaluate("t => window.__seek(t)", COVER_TIME)
        tab.screenshot(path=str(OUT / "oring-motion-cover.png"))
        tab.close()

        with tempfile.TemporaryDirectory(prefix="oring-frames-") as tmp:
            frames = Path(tmp) / "frames"
            report = renderer.frames(page, frames, WIDTH, HEIGHT, fps=FPS, scale=1)
            encode_mp4(frames, OUT / "oring-motion.mp4", FPS)
            _ffmpeg([
                "-framerate", str(FPS), "-i", str(frames / "%05d.png"),
                "-vf", "fps=12,scale=540:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
                       "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                "-loop", "0", str(OUT / "oring-motion.gif"),
            ])
    sizes = {name: round((OUT / name).stat().st_size / 1024 / 1024, 2)
             for name in ("oring-motion.mp4", "oring-motion-cover.png", "oring-motion.gif")}
    print(json.dumps({"frames": report["frames"], "seconds": report["timeline"]["duration"], "MB": sizes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
