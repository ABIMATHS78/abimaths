"""Cut each companion's head (hair, face and neck) out of the owner's full-body picture of them, background removed,
for the home page's 3D companion (static/preview/home/live/heads/<slug>.webp, 512 px square, transparent around the
person and fading out at the neck). Also writes heads.json: the colour of their jacket, for the 3D body under the head.

python cut_heads.py <out folder> <folder of full-body pictures, <slug>.jpg or .webp> [<slug>=<extra picture> ...]
Needs rembg (model isnet-general-use), numpy and Pillow.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(sys.argv[2])
pictures = {p.stem: p for p in SRC.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png")}
for extra in sys.argv[3:]:
    slug, _, path = extra.partition("=")
    pictures[slug] = Path(path)

session = new_session("isnet-general-use")
colours = json.loads((OUT / "heads.json").read_text()) if (OUT / "heads.json").exists() else {}


def hexof(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


for slug, path in sorted(pictures.items()):
    if (OUT / f"{slug}.webp").exists() and slug in colours:
        continue
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = 1400 / max(im.size)
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.LANCZOS)
    W, H = im.size
    alpha = np.array(remove(im, session=session, only_mask=True), dtype=np.float32) / 255.0
    solid = alpha > 0.5
    rows = np.where(solid.sum(1) > 3)[0]
    top, bottom = rows[0], rows[-1]
    # A standing person is about seven and a third heads tall; a portrait cut off at the chest is about two.
    full = bottom < H - 4
    head_h = (bottom - top) / (7.3 if full else 2.1)
    band = solid[top: int(top + head_h)]
    xs = np.where(band.any(0))[0]
    cx = (xs.min() + xs.max()) / 2 if len(xs) else W / 2
    side = int(head_h * 1.55)
    left = int(round(cx - side / 2)); y0 = int(top - 0.05 * side)
    box = (left, y0, left + side, y0 + side)
    rgba = Image.merge("RGBA", (*im.split(), Image.fromarray((alpha * 255).astype(np.uint8))))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba.crop((max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))), (max(0, -box[0]), max(0, -box[1])))
    head = canvas.resize((512, 512), Image.Resampling.LANCZOS)
    a = np.array(head.getchannel("A"), dtype=np.float32)
    # fade out from the chin down, so the neck meets the 3D neck softly
    yy = np.arange(512)[:, None] / 511.0
    a *= np.clip((0.97 - yy) / 0.16, 0, 1)
    head.putalpha(Image.fromarray(a.astype(np.uint8)))
    head.save(OUT / f"{slug}.webp", "WEBP", quality=82, method=6)
    # the jacket's colour, for the body: the person either side of the middle, a little below the head
    px = np.array(im); by = int(top + head_h * 1.9); hb = int(head_h * 0.5)
    sl = solid[by: by + hb]; pb = px[by: by + hb]
    l0, l1 = int(cx - head_h * 0.95), int(cx - head_h * 0.45); r0, r1 = int(cx + head_h * 0.45), int(cx + head_h * 0.95)
    sides = np.concatenate([pb[:, l0:l1][sl[:, l0:l1]], pb[:, r0:r1][sl[:, r0:r1]]])
    jacket = np.median(sides, axis=0) if len(sides) else np.array([60, 60, 80])
    colours[slug] = {"jacket": hexof(jacket)}
    (OUT / "heads.json").write_text(json.dumps(colours, indent=0, sort_keys=True))
    print(slug, colours[slug], flush=True)
print("done", len(colours))
