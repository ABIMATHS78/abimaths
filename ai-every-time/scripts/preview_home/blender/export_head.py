"""Write a companion's fitted photo-face head as an OBJ (metres, y up, facing +z: the page's rest frame) with its baked
texture, for Blender (build_hightop.py, refine_face.py).

    python scripts/preview_home/blender/export_head.py mojeed-abisiga <outdir> [--stock] [--shape f.bin] [--tex f.webp]

Run from ai-every-time/ with the photo-faces Python (numpy, pillow). Writes <outdir>/head.obj, head_rgb.png,
head_alpha.png and head.json (vertex count, the face's catalog landmarks). --shape and --tex take the shape and
texture from other files than the page's own (live/faces3d/<slug>.bin and .webp), e.g. fit.py's before refining.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/preview_home/photo_faces"))
import glb  # noqa: E402

LIVE = ROOT / "static/preview/home/live"


def main():
    slug, out = sys.argv[1], Path(sys.argv[2])
    stock = "--stock" in sys.argv
    opt = lambda k: Path(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else None
    out.mkdir(parents=True, exist_ok=True)
    look = json.loads((LIVE / "companions.json").read_text())["people"][slug]["look"]
    ph = look["photo"]
    g = glb.read(LIVE / "people" / f"{ph['face']}-head.glb")
    m = g["meshes"]["face"]
    P = m["pos"].copy()
    if not stock:
        q = np.frombuffer((opt("--shape") or LIVE / ph["shape"]).read_bytes(), "<i2").astype(np.float64)
        P += q[: len(P) * 3].reshape(-1, 3) * ph["step"]
        tex = Image.open(opt("--tex") or LIVE / ph["tex"]).convert("RGBA")
    else:
        tex = g["images"][m["image"]]
    W = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1) / 100.0          # cm z-up facing -y -> m y-up facing +z
    uv = m["uv"]
    with open(out / "head.obj", "w") as f:
        f.write("mtllib head.mtl\no head\n")
        for v in W:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in uv:
            f.write(f"vt {t[0]:.6f} {1 - t[1]:.6f}\n")
        f.write("usemtl head\n")
        for a, b, c in m["index"] + 1:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    (out / "head.mtl").write_text("newmtl head\nmap_Kd head_rgb.png\n")
    a = np.asarray(tex)
    Image.fromarray(a[:, :, :3]).save(out / "head_rgb.png")
    Image.fromarray(a[:, :, 3]).save(out / "head_alpha.png")
    cat = [l for l in (LIVE / "person-build.js").read_text().splitlines() if l.strip().startswith(f'{{"id":"{ph["face"]}"')][0]
    lm = json.loads(cat.strip().rstrip(","))["head"]["landmarks"]
    (out / "head.json").write_text(json.dumps({"slug": slug, "face": ph["face"], "verts": len(W), "landmarks": lm,
                                               "bbox": [W.min(0).tolist(), W.max(0).tolist()]}, indent=1))
    print(out, len(W), W.min(0).round(4), W.max(0).round(4))


if __name__ == "__main__":
    main()
