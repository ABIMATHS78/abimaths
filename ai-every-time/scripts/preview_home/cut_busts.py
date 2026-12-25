"""Cut each companion's upper body (head, shoulders and chest) out of the owner's full-body picture of them, with the
background removed, and find the face's landmarks, for the home page's living portrait (live/portrait.js).

Writes, for each companion, into <out folder>:
  <slug>.webp  900 x 928, transparent around the person, fading out at the bottom and the sides
  <slug>.json  {"w", "h", "lm": [[x, y, z] x 478] in the picture's pixels (MediaPipe's face mesh with irises; z in the
               same pixels, smaller is nearer), "shoulder": the y where the shoulders start, "neck": [left x, right x]
               of the neck just under the chin}

python cut_busts.py <out folder> <folder of full-body pictures, <slug>.jpg or .webp> <face_landmarker.task>
       [<slug>=<extra picture> ...]
Needs rembg (model isnet-general-use), mediapipe, pymatting, numpy and Pillow. The landmarker model is MediaPipe's
face_landmarker.task (storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/).
"""
import json
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from pymatting import estimate_foreground_ml
from rembg import new_session, remove

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(sys.argv[2])
pictures = {p.stem: p for p in SRC.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png")}
for extra in sys.argv[4:]:
    slug, _, path = extra.partition("=")
    pictures[slug] = Path(path)

W, H = 900, 928
session = new_session("isnet-general-use")
landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=sys.argv[3], delegate=mpt.BaseOptions.Delegate.CPU), num_faces=1))


def landmarks(rgb: Image.Image):
    r = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.array(rgb))))
    return r.face_landmarks[0] if r.face_landmarks else None


for slug, path in sorted(pictures.items()):
    if (OUT / f"{slug}.webp").exists() and (OUT / f"{slug}.json").exists():
        continue
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    # Where the person is, on a small copy: the top of their hair, their height, the middle of their head.
    small = im.resize((im.width // 3, im.height // 3))
    m = np.array(remove(small, session=session, only_mask=True)) > 128
    rows = np.where(m.sum(1) > 2)[0]
    top, bottom = rows[0] * 3, rows[-1] * 3
    full = bottom < im.height - 12
    head_h = (bottom - top) / (7.3 if full else 2.1)          # a standing person is about 7.3 heads tall
    band = m[rows[0]: rows[0] + int(head_h / 3)]
    xs = np.where(band.any(0))[0]
    cx = (xs.min() + xs.max()) / 2 * 3
    # The bust: 3 heads wide, as tall as the picture's shape asks, from just above the hair.
    bw = head_h * 3.0; bh = bw * H / W
    box = (int(round(cx - bw / 2)), int(round(top - 0.14 * head_h)), int(round(cx + bw / 2)), int(round(top - 0.14 * head_h + bh)))
    crop = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
    crop.paste(im.crop((max(0, box[0]), max(0, box[1]), min(im.width, box[2]), min(im.height, box[3]))), (max(0, -box[0]), max(0, -box[1])))
    bust = crop.resize((W, H), Image.Resampling.LANCZOS)
    alpha = np.array(remove(bust, session=session, only_mask=True), dtype=np.float32)
    # Clean edges: the softest fringe trimmed, and the colour of every part-see-through pixel worked out without the
    # background mixed in (no pale or dark halo round the hair).
    a = np.clip((alpha / 255 - 0.06) / 0.94, 0, 1)
    fg = estimate_foreground_ml(np.asarray(bust, dtype=np.float64) / 255, a)
    alpha = a * 255
    # fade out at the bottom and at the sides, where the picture is cut off
    yy = np.arange(H)[:, None] / (H - 1); xx = np.arange(W)[None, :] / (W - 1)
    alpha *= np.clip((0.99 - yy) / 0.2, 0, 1) * np.clip(xx / 0.05, 0, 1) * np.clip((1 - xx) / 0.05, 0, 1)
    out = Image.fromarray((np.clip(fg, 0, 1) * 255).astype(np.uint8)); out.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    out.save(OUT / f"{slug}.webp", "WEBP", quality=80, method=6)
    # The face's landmarks, found on a close crop of the face made larger, then put back in the bust's pixels.
    fs = head_h * 1.6 * W / bw                                   # the face crop's size, in bust pixels
    fx0, fy0 = W / 2 - fs / 2, 0.14 * head_h * W / bw - 0.1 * fs
    face = bust.crop((int(fx0), int(fy0), int(fx0 + fs), int(fy0 + fs))).resize((768, 768), Image.Resampling.LANCZOS)
    lm = landmarks(face)
    if lm is not None:
        k = int(fs)   # the face crop's side in bust pixels: MediaPipe's x, y and z are fractions of it
        pts = [[round(int(fx0) + p.x * k, 1), round(int(fy0) + p.y * k, 1), round(p.z * k, 1)] for p in lm]
    else:
        lm = landmarks(bust)
        if lm is None:
            print(slug, "NO FACE FOUND", flush=True); continue
        pts = [[round(p.x * W, 1), round(p.y * H, 1), round(p.z * W, 1)] for p in lm]
    # where the shoulders start: the first row under the chin much wider than the face
    chin = pts[152][1]; face_w = abs(pts[454][0] - pts[234][0])
    solid = alpha > 128
    shoulder = H - 1
    for y in range(int(chin), H):
        xs = np.where(solid[y])[0]
        if len(xs) and xs.max() - xs.min() > 1.75 * face_w:
            shoulder = y; break
    shoulder = max(shoulder, int(chin + 0.3 * face_w))   # a portrait's shoulders can start right under the chin
    ny = min(H - 1, int(chin + 0.12 * face_w)); xs = np.where(solid[ny])[0]
    neck = [int(xs.min()), int(xs.max())] if len(xs) else [int(W / 2 - face_w / 3), int(W / 2 + face_w / 3)]
    (OUT / f"{slug}.json").write_text(json.dumps({"w": W, "h": H, "shoulder": shoulder, "neck": neck, "lm": pts}, separators=(",", ":")))
    print(slug, "face", round(face_w), "chin", round(chin), "shoulder", shoulder, flush=True)
print("done")
