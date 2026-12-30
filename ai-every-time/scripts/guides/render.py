"""Renders the graphics and printable downloads of the guides written here (app/guide_data) from the HTML in
scripts/guides/<guide>/: graphic.html becomes static/guides/<guide>.webp, and each NAME.pdf.html becomes NAME.pdf in
the guide's downloads/ folder.

Run from ai-every-time/:  python scripts/guides/render.py [GUIDE ...]

Still graphics (the founder's guides, styled with _shared/cover.css; and 10 each of the companions' third and fourth
batches, 29 and 30 December 2026, styled with _shared/motion.css and icons.css but with no data-motion) are a
1024 x 1024 design saved at twice the pixels so their words stay sharp.

Motion graphics (the companions' guides: 40 in two batches of twenty, 26 December 2026, and 10 each of the third and
fourth batches of twenty, 29 and 30 December 2026; styled with _shared/motion.css and _shared/motion.js): a
graphic.html whose <html> tag says data-motion="SECONDS" becomes an ANIMATED WebP, 1024 x 1024, that loops forever.
SECONDS is when the last animation has finished; the renderer pauses every animation (document.getAnimations(): CSS
animations and element.animate()), seeks them all to each frame time t = 0, 1/fps, ... SECONDS and screenshots the
page, so the result never depends on the clock. The frame at SECONDS, the complete infographic, is then held for
data-hold seconds (default 2.5) before the loop starts again. Optional on <html>: data-fps (default 13), data-hold.
Frames that don't change are merged. Frame 0 is a 20 ms copy of the final frame, so anything that shows only the
first frame (a link preview, a still thumbnail) shows the complete infographic; data-poster="none" leaves it out. The
WebP is lossy; if it comes out over 1.2 MB the quality steps down, and over 2 MB it fails.
The held last frame is a full-canvas key frame encoded straight from its screenshot (see encode()), so it shows
exactly the final state: no faint leftovers ("ghosting") of earlier frames, which libwebp's frame-patching left in
pale fills before. No per-graphic workaround is needed.

  python scripts/guides/render.py GUIDE                       render static/guides/GUIDE.webp (still or motion)
  python scripts/guides/render.py --html X.html --out Y.webp  render any HTML file to any WebP, the same way
  ... --frames DIR                                            also save PNG stills (start, 25%, 50%, 75%, final, or
                                                              the times given by --at 0,2.5,7.5) to DIR, to check them
  ... --frames DIR --no-webp                                  only the stills
  ... --fps 13 --quality 82 --scale 1                         override frame rate, starting quality, device scale
                                                              (1.5 renders at 1536 and scales down, softer text edges)

It needs Playwright and a Chromium: pip install -r scripts/screenshots/requirements.txt, then playwright install
chromium. If Playwright's own Chromium is missing, it uses another Chromium found under $PLAYWRIGHT_BROWSERS_PATH
(or $CHROMIUM). Each page waits for its fonts (and for motion.js to finish), so no text is drawn in a stand-in typeface.
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import struct
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import Browser, Page, sync_playwright

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent  # ai-every-time/
GRAPHICS = APP / "static" / "guides"
GUIDES = APP / "app" / "guide_data"
SIZE, SCALE = 1024, 2
FPS, HOLD, QUALITY = 13, 2.5, 82
TARGET, CAP = 1_200_000, 2_000_000  # bytes: aim under TARGET, never over CAP

SEEK = """t => { for (const a of document.getAnimations()) { a.pause(); a.currentTime = t; } }"""


def rel(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(APP)) if path.is_relative_to(APP) else str(path)


def launch(p) -> Browser:
    try:
        return p.chromium.launch()
    except Exception as first:  # Playwright's own build missing: fall back to a Chromium that is installed
        roots = [os.environ.get("PLAYWRIGHT_BROWSERS_PATH", ""), "/opt/pw-browsers", str(Path.home() / ".cache/ms-playwright")]
        found = [os.environ["CHROMIUM"]] if os.environ.get("CHROMIUM") else []
        for root in filter(None, roots):
            found += sorted(glob.glob(f"{root}/chromium-*/chrome-linux*/chrome"), reverse=True)
            found += sorted(glob.glob(f"{root}/chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell"), reverse=True)
        for exe in found:
            try:
                return p.chromium.launch(executable_path=exe)
            except Exception:
                continue
        raise first


def load(page: Page, html: Path) -> float:
    """Opens the page, waits for fonts and motion.js, and returns its data-motion length (0 for a still)."""
    page.goto(html.resolve().as_uri())
    page.evaluate("document.fonts.ready.then(() => true)")
    page.wait_for_function("!document.querySelector('script[src*=\"motion.js\"]') || document.documentElement.dataset.ready === '1'", timeout=15000)
    missing = page.evaluate("""() => [...new Set([...document.querySelectorAll('*')].map(e => getComputedStyle(e).fontFamily.split(',')[0].replace(/"/g, '').trim()))]
        .filter(f => !['serif', 'sans-serif', 'monospace'].includes(f) && !document.fonts.check('16px "' + f + '"'))""")
    if missing:
        print(f"  note: fonts not available, falling back for: {', '.join(missing)}")
    stage = page.evaluate("(() => { const s = document.querySelector('.stage'); if (!s) return null; const r = s.getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]; })()")
    if stage:
        print(f"  stage: {stage[0]} x {stage[1]} px")
    errors = page.evaluate("window.__motionErrors || []")
    for e in errors:
        print(f"  motion.js: {e}")
    return float(page.evaluate("document.documentElement.dataset.motion || 0") or 0)


def shot(page: Page, scale: float) -> Image.Image:
    img = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
    if scale != 1:
        img = img.resize((SIZE, SIZE), Image.LANCZOS)
    return img


def frame_at(page: Page, t: float, scale: float) -> Image.Image:
    page.evaluate(SEEK, t * 1000)
    page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    return shot(page, scale)


def _chunks(webp: bytes):
    """The (tag, payload) chunks of a RIFF WebP file."""
    p = 12
    while p < len(webp):
        tag, n = webp[p:p + 4], struct.unpack("<I", webp[p + 4:p + 8])[0]
        yield tag, webp[p + 8:p + 8 + n]
        p += 8 + n + (n & 1)


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack("<I", len(payload)) + payload + (b"\0" if len(payload) & 1 else b"")


def encode(imgs: list[Image.Image], durs: list[int], q: int) -> bytes:
    """The animated WebP of imgs (durations in ms) at quality q, its last frame (the held, complete infographic) a
    full-canvas key frame.

    libwebp's animation encoder (with minimize_size, which keeps the files small) stores each frame as a patch over
    the one before and, in lossy mode, treats pixels that changed by less than a small tolerance as unchanged. A pale
    fill that fades in over many frames, each step under the tolerance, is then never fully drawn, and the held frame
    shows faint patches of earlier frames ("ghosting"). So every frame but the last goes through the animation
    encoder as before, and the last one is encoded on its own, straight from its screenshot, and appended as a
    full-canvas frame that replaces the canvas (no blending): what is held is exactly a still WebP of the final state.
    It costs about the size of one still (60-120 KB)."""
    if len(imgs) == 1:
        buf = io.BytesIO()
        imgs[0].save(buf, "WEBP", quality=q, method=4)
        return buf.getvalue()
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:-1], duration=durs[:-1], loop=0, quality=q,
                 method=4, minimize_size=True)
    anim = buf.getvalue()
    if b"ANMF" not in anim[:4096]:  # a single frame before the last is saved as a still: no animation to extend
        buf = io.BytesIO()
        imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=durs, loop=0, quality=q, method=4)
        return buf.getvalue()
    still = io.BytesIO()
    imgs[-1].save(still, "WEBP", quality=q, method=4)
    bits = b"".join(_chunk(t, p) for t, p in _chunks(still.getvalue()) if t in (b"ALPH", b"VP8 ", b"VP8L"))
    w, h = imgs[-1].size
    # ANMF header: x/2, y/2, width-1, height-1, duration (3 bytes each, little-endian), flags (2 = don't blend)
    head = b"".join(v.to_bytes(3, "little") for v in (0, 0, w - 1, h - 1, durs[-1])) + bytes([2])
    body = anim[12:] + _chunk(b"ANMF", head + bits)
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WEBP" + body


def motion(page: Page, html: Path, out: Path | None, length: float, fps: float, quality: int, scale: float,
           frames_dir: Path | None, at: list[float] | None) -> None:
    root = page.evaluate("(({fps, hold, poster}) => ({fps, hold, poster}))(document.documentElement.dataset)")
    fps = fps or float(root["fps"] or FPS)
    hold = float(root["hold"] or HOLD)
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)
        times = at if at is not None else [0, length * 0.25, length * 0.5, length * 0.75, length]
        for t in times:
            p = frames_dir / f"{html.stem}-{t:05.2f}s.png"
            frame_at(page, t, scale).save(p)
            print(f"  {p}")
    if out is None:
        return
    n = max(1, round(length * fps))
    imgs, durs = [], []
    step = 1000 / fps
    for i in range(n + 1):
        img = frame_at(page, min(i / fps, length), scale)
        if imgs and img.tobytes() == imgs[-1].tobytes():
            durs[-1] += step
        else:
            imgs.append(img)
            durs.append(step)
    durs[-1] = hold * 1000  # the complete infographic, held still
    if root["poster"] != "none" and len(imgs) > 1:
        # Frame 0 is the complete infographic for 20 ms: anything that shows only the first frame (link previews,
        # thumbnails) shows the finished graphic, and in the loop it follows the identical held frame unseen.
        imgs.insert(0, imgs[-1])
        durs.insert(0, 20)
    durs = [max(20, round(d)) for d in durs]
    out.parent.mkdir(parents=True, exist_ok=True)
    q = quality
    while True:
        data = encode(imgs, durs, q)
        size = len(data)
        if size <= TARGET or q <= 50:
            break
        q -= 8
    if size > CAP:
        raise SystemExit(f"{out}: {size:,} bytes is over the 2 MB cap even at quality {q}: fewer moving parts, a shorter data-motion or a lower --fps")
    out.write_bytes(data)
    total = sum(durs) / 1000
    print(f"{rel(out)}: {size:,} bytes, {len(imgs)} frames ({n + 1} rendered at {fps:g} fps), {total:.1f} s a loop, quality {q}"
          + ("" if size <= TARGET else "  (over the 1.2 MB target)"))


def render_html(page: Page, html: Path, out: Path | None, *, fps: float = 0, quality: int = QUALITY, scale: float = 1,
                frames_dir: Path | None = None, at: list[float] | None = None) -> None:
    """Renders one graphic.html to out (a still or, if it declares data-motion, an animated WebP)."""
    page.set_viewport_size({"width": SIZE, "height": SIZE})
    length = load(page, html)
    if length > 0:
        motion(page, html, out, length, fps, quality, scale, frames_dir, at)
    elif out is not None:
        Image.open(io.BytesIO(page.screenshot())).convert("RGB").save(out, "WEBP", quality=90, method=6)
        print(f"{rel(out)}: {out.stat().st_size:,} bytes")


def is_motion(html: Path) -> bool:
    return "data-motion" in html.read_text(encoding="utf-8").split("<head", 1)[0]


def render(browser: Browser, folder: Path, opts) -> None:
    gid = folder.name
    if not (GUIDES / gid).is_dir():
        raise SystemExit(f"There's no written guide called {gid} in app/guide_data")
    graphic = folder / "graphic.html"
    if graphic.exists():
        scale = opts.scale if is_motion(graphic) else SCALE
        page = browser.new_page(device_scale_factor=scale)
        out = None if opts.no_webp else GRAPHICS / f"{gid}.webp"
        render_html(page, graphic, out, fps=opts.fps, quality=opts.quality, scale=scale,
                    frames_dir=opts.frames, at=opts.at)
        page.close()
    if opts.frames or opts.no_webp:
        return
    page = browser.new_page(device_scale_factor=SCALE)
    for html in sorted(folder.glob("*.pdf.html")):
        page.goto(html.as_uri())
        page.evaluate("document.fonts.ready.then(() => true)")
        out = GUIDES / gid / "downloads" / html.name.removesuffix(".html")
        page.pdf(path=str(out), prefer_css_page_size=True, print_background=True)
        print(f"{out.relative_to(APP)}: {out.stat().st_size:,} bytes")
    page.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("guides", nargs="*", help="guide folders in scripts/guides (default: all)")
    ap.add_argument("--html", type=Path, help="render this HTML file instead of guide folders")
    ap.add_argument("--out", type=Path, help="with --html: the WebP to write")
    ap.add_argument("--frames", type=Path, help="also save PNG stills of a motion graphic to this folder")
    ap.add_argument("--at", type=lambda s: [float(x) for x in s.split(",")], help="times in seconds for --frames, e.g. 0,3,7.5")
    ap.add_argument("--no-webp", action="store_true", help="with --frames: save only the stills")
    ap.add_argument("--fps", type=float, default=0, help=f"frames per second (default: data-fps or {FPS})")
    ap.add_argument("--quality", type=int, default=QUALITY, help=f"starting WebP quality (default {QUALITY})")
    ap.add_argument("--scale", type=float, default=1, help="device scale for motion graphics (1 or 1.5)")
    opts = ap.parse_args()
    with sync_playwright() as p:
        browser = launch(p)
        if opts.html:
            if not opts.out and not opts.frames:
                ap.error("--html needs --out and/or --frames")
            scale = opts.scale if is_motion(opts.html) else SCALE
            page = browser.new_page(device_scale_factor=scale)
            render_html(page, opts.html, None if opts.no_webp else opts.out, fps=opts.fps, quality=opts.quality,
                        scale=scale, frames_dir=opts.frames, at=opts.at)
        else:
            names = opts.guides
            folders = [HERE / n for n in names] if names else sorted(q for q in HERE.iterdir() if q.is_dir() and q.name[0] != "_")
            for folder in folders:
                render(browser, folder, opts)
        browser.close()


if __name__ == "__main__":
    main()
