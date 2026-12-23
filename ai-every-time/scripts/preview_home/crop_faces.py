"""Cut a square face for each companion from the owner's full-body picture (the person found with rembg)."""
import csv, sys, io
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from rembg import new_session, remove

# python crop_faces.py <out folder> <folder of the owner's full-body pictures, <slug>.jpg>; needs rembg (model isnet-general-use)
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(sys.argv[2])
session = new_session('isnet-general-use')
files = {p.stem: p for p in SRC.iterdir() if p.suffix in ('.jpg', '.webp')}
for slug, path in sorted(files.items()):
    if (OUT / f'{slug}.webp').exists():
        continue
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    W, H = im.size
    small = im.resize((W // 3, H // 3))
    a = np.array(remove(small, session=session, only_mask=True)) > 128
    rows = np.where(a.sum(1) > 2)[0]
    y0 = rows[0] * 3
    band = a[rows[0]: rows[0] + int(0.07 * H / 3)]
    xs = np.where(band.any(0))[0]
    cx = (xs.min() + xs.max()) / 2 * 3
    hw = (xs.max() - xs.min()) * 3
    side = int(max(2.5 * hw, 0.17 * H))
    left = int(np.clip(cx - side / 2, 0, W - side)); top = int(max(0, y0 - 0.03 * H))
    face = im.crop((left, top, left + side, top + side)).resize((160, 160), Image.Resampling.LANCZOS)
    face.save(OUT / f'{slug}.webp', 'WEBP', quality=84, method=6)
    print(slug, flush=True)
print('done')
