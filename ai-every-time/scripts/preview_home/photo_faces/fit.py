"""Give a companion's 3D face their own photo's face: its shape fitted to the photo, and the photo baked into the head.

    python scripts/preview_home/photo_faces/fit.py amahle-ndlovu [kwame-asante ...]     # some companions
    python scripts/preview_home/photo_faces/fit.py --all                               # every companion

Run from ai-every-time/ with a Python that has mediapipe, opencv, numpy, scipy and pillow (see README.md). For each
companion it writes, into static/preview/home/live/faces3d/:
  <slug>.webp  their stock head's texture with the photo's face baked in (RGB, in the stock head's own colours, so the
               page's skin recolour gives the photo's colours), and in alpha how much of each texel is photo (where the
               stock eyebrows, lips, eyelid colour and beard are not painted any more)
  <slug>.bin   how far each vertex of the head's meshes moves (bind pose, centimetres x 1/STEP, Int16 xyz), so the
               face takes the photo's proportions; applied before skinning, so the face bones still work
and faces3d/index.json, what build_people.py reads to point companions.json at them.
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(__file__))
import glb  # noqa: E402
import landmarks  # noqa: E402
import raster  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "static/preview/home/live"
OUT = LIVE / "faces3d"
WORK = Path(os.environ.get("PHOTO_FACES_WORK", "/tmp/photo-faces"))
STEP = 0.002          # cm per unit in the .bin
TEX = 1024            # the baked texture's size (the stock heads' textures are 1024 too)
RS = 640              # the frontal render the stock head's landmarks are found on

# MediaPipe face mesh indices
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
             150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
EYE_SET = set(EYE_A + EYE_B)
LIPS_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
SKIN_PROBES = [50, 280, 101, 330, 205, 425, 117, 346, 151, 9, 108, 337]   # cheeks and forehead
EYE_BACK = 0.12       # cm the eyeballs sit further back than the skin round them moved (see Fit.shape)
RENDER_GAIN = 1.5     # how much brighter (linear) the page's lit face comes out than its look.colors.skin
FACE_GAIN = 1.2      # the photo's face skin over the stock head's catalog skin mean (typical of the stock faces)
RIM_W = 3.0           # how much more the eyelids' and lips' edges must follow the photo than the rest
BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
BROW_A = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]          # each brow's outline
BROW_B = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]


def lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def smoothstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def catalog():
    """The head entries of person-build.js's SOURCES (skin mean, ranges) by id."""
    out = {}
    for line in (LIVE / "person-build.js").read_text().splitlines():
        s = line.strip().rstrip(",")
        if s.startswith('{"id":'):
            d = json.loads(s)
            out[d["id"]] = d
    return out


def companions():
    return json.loads((LIVE / "companions.json").read_text())["people"]


def photo_url(url):
    """The address of the picture itself: a Google Drive sharing link opens a page about the file, so it's swapped
    for the file's large thumbnail, which is the picture (as app/photos.py does)."""
    import re
    m = re.match(r"https://drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:export=\w+&)?id=)([\w-]+)", url.strip())
    return f"https://drive.google.com/thumbnail?id={m.group(1)}&sz=w2000" if m else url.strip()


def photo_for(slug):
    """The companion's picture (the "ai learning companion image" column of app/starter_companions.csv), cached.
    What comes back must be a picture (a page or an error isn't kept, so the next run tries again)."""
    import csv
    import io
    p = WORK / "photos" / f"{slug}.img"
    if p.exists():
        try:
            return np.asarray(Image.open(p).convert("RGB"))
        except Exception:
            p.unlink()                                       # a bad copy from an earlier run: fetch it again
    rows = {r["slug"]: r for r in csv.DictReader(open(ROOT / "app/starter_companions.csv", encoding="utf-8"))}
    url = rows.get(slug, {}).get("ai learning companion image", "").strip()
    if not url:
        raise RuntimeError("no picture in app/starter_companions.csv")
    data, err = None, None
    for attempt in range(3):
        try:
            req = urllib.request.Request(photo_url(url), headers={"User-Agent": "photo-faces/1"})
            data = urllib.request.urlopen(req, timeout=60).read()
            break
        except Exception as e:  # a flaky network: try again
            err = e
    if data is None:
        raise RuntimeError(f"the picture couldn't be downloaded ({err})")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise RuntimeError(f"the picture's address doesn't give a picture ({url[:80]})")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return np.asarray(img)


# ------------------------------------------------------------------------------------------------ the stock head


class Head:
    """A stock head: its meshes, texture, and its landmarks found on a frontal render of it."""

    def __init__(self, face_id):
        self.id = face_id
        g = glb.read(LIVE / "people" / f"{face_id}-head.glb")
        self.meshes = g["meshes"]
        j = g["json"]
        self.joint_names = [j["nodes"][n]["name"] for n in j["skins"][0]["joints"]]
        self.face = g["meshes"]["face"]
        self.tex = np.asarray(g["images"][self.face["image"]].convert("RGB")).astype(np.float64) / 255
        self.cat = catalog()[face_id]
        r = self.cat["head"]["ranges"]
        T = self.face["index"]
        self.inner = T[r["inner"][0] // 3:(r["inner"][0] + r["inner"][1]) // 3]
        self.outer = np.concatenate([T[:r["inner"][0] // 3], T[(r["inner"][0] + r["inner"][1]) // 3:]])
        self.inner_verts = np.unique(self.inner)
        iv = self.inner_verts
        dom = self.face["joints"][iv, np.argmax(self.face["weights"][iv], 1)]
        eyev = iv[np.isin([self.joint_names[j] for j in dom], ["Bip01_LEye", "Bip01_REye"])]
        lo = r["inner"][0] // 3
        self.eye_tri_ids = lo + np.where(np.isin(self.inner, eyev).all(1))[0]
        P = self.face["pos"]
        # the frontal frame: u right, v down, d away from the viewer (MediaPipe's own convention), in render pixels
        top = P[:, 2].max()
        self.sc = RS / 30.0
        self.c = np.array([0.0, top - 15.0])
        self.render()

    def to_r(self, P):
        """Mesh positions (cm, z up, facing -y) to the frontal render's (u, v, d) pixels."""
        return np.stack([RS / 2 + P[:, 0] * self.sc, RS / 2 - (P[:, 2] - self.c[1]) * self.sc, P[:, 1] * self.sc], 1)

    def from_r_delta(self, D):
        """A displacement in render pixels back to mesh centimetres."""
        return np.stack([D[:, 0] / self.sc, D[:, 2] / self.sc, -D[:, 1] / self.sc], 1)

    def render(self):
        f = self.face
        R = self.to_r(f["pos"])
        tb, ba = raster.rasterize(R[:, :2], f["index"], RS, RS, depth=-R[:, 2])
        self.r_tri, self.r_bary = tb, ba
        self.r_depth = np.where(tb >= 0, raster.interp(R[:, 2:3], f["index"], tb, ba)[:, :, 0], np.inf)
        self.r_img = shaded(self, f["pos"], lin(self.tex))
        res = landmarks.detect(self.r_img)
        if res is None:
            raise RuntimeError(f"{self.id}: no face found on the stock head's render")
        self.lm = res["pts"]
        # MediaPipe's depth and the mesh's: z_mp = a d + b, from where the landmarks sit on the render
        u = np.clip(self.lm[:468, 0].astype(int), 0, RS - 1)
        v = np.clip(self.lm[:468, 1].astype(int), 0, RS - 1)
        d = self.r_depth[v, u]
        ok = np.isfinite(d)
        a, b = np.polyfit(d[ok], self.lm[:468, 2][ok], 1)
        self.zmap = (float(a), float(b))


def shaded(h, P, tex_lin):
    """The head's face mesh at positions P, frontal, textured (linear RGB texture) and softly lit from the front and
    above, so the landmarker sees a lit face (uint8 RGB, RS x RS)."""
    f = h.face
    R = h.to_r(P)
    tb, ba = raster.rasterize(R[:, :2], f["index"], RS, RS, depth=-R[:, 2])
    uv = raster.interp(f["uv"], f["index"], tb, ba)
    n = raster.interp(f["normal"], f["index"], tb, ba)
    ok = tb >= 0
    img = np.ones((RS, RS, 3))
    u = np.clip((uv[ok, 0] * TEX).astype(int), 0, TEX - 1)
    v = np.clip((uv[ok, 1] * TEX).astype(int), 0, TEX - 1)
    shade = 0.55 + 0.45 * np.clip(-n[ok, 1] * 0.9 + n[ok, 2] * 0.3, 0, 1)
    img[ok] = srgb(tex_lin[v, u] * shade[:, None] * 1.3)
    return (img * 255).astype(np.uint8)


_sface = None


def identity(photo, img):
    """How alike two faces look to OpenCV's SFace recogniser (cosine; about 0.36 and up: the same person), or None
    without its model (face_recognition_sface_2021dec.onnx in the models folder)."""
    global _sface
    path = os.path.join(landmarks.MODELS, "face_recognition_sface_2021dec.onnx")
    if not os.path.exists(path):
        return None
    if _sface is None:
        _sface = cv2.FaceRecognizerSF.create(path, "")

    def emb(rgb):
        s = min(1.0, 1200 / max(rgb.shape[:2]))
        im = cv2.cvtColor(cv2.resize(rgb, (int(rgb.shape[1] * s), int(rgb.shape[0] * s))), cv2.COLOR_RGB2BGR)
        det = cv2.FaceDetectorYN.create(os.path.join(landmarks.MODELS, "face_detection_yunet_2023mar.onnx"), "", (im.shape[1], im.shape[0]), 0.5)
        _, faces = det.detect(im)
        if faces is None or not len(faces):
            return None
        return _sface.feature(_sface.alignCrop(im, max(faces, key=lambda r: r[2] * r[3])))
    a, b = emb(photo), emb(img)
    if a is None or b is None:
        return None
    return round(float(_sface.match(a, b, cv2.FaceRecognizerSF_FR_COSINE)), 3)


# ------------------------------------------------------------------------------------------------ fitting


def umeyama(src, dst):
    """The similarity (s, R, t) taking src points to dst (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    s = (S * d).sum() / (a ** 2).sum() * len(src)
    return s, R, md - s * R @ ms


def poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts[:, :2]).astype(np.int32)], 1)
    return m


class Fit:
    def __init__(self, slug, look, head, photo, res, opts):
        self.slug, self.look, self.h, self.photo, self.res, self.o = slug, look, head, photo, res, opts
        h = head
        q = res["pts"][:468]
        s_pts = h.lm[:468]
        # the photo's landmarks into the render's frame (turning the head to face front)
        self.s, self.R, self.t = umeyama(q, s_pts)
        qf = (self.s * (self.R @ q.T)).T + self.t
        resid = qf - s_pts
        # in-plane: the face's proportions. Depth from a single photo is a guess: only a little of it.
        resid[:, 2] *= opts.get("depth", 0.3)
        lim = 2.5 * h.sc
        self.clipped = float((np.abs(resid[:, :2]) >= lim).any(1).mean())
        resid = np.clip(resid, -lim, lim)
        self.resid = resid
        self.s_pts = s_pts

    def shape(self):
        """Displacements (cm) for every mesh of the head file: {name: (V,3)}.

        The face's surface is bent smoothly (least change of its Laplacian, so wrinkles of the stock face's shape are
        kept) so that where each landmark sits on the stock head moves to where the photo has it; the back of the
        head, the ears and the bottom of the neck stay put, so the hair, the scarf and the body still fit."""
        h, f = self.h, self.h.face
        P = f["pos"]
        key = np.round(P / 1e-3).astype(np.int64)
        _, weld, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        n = len(weld)
        # the surface (eyes, teeth and tongue are separate pieces and move as wholes afterwards)
        tris = inv[h.outer]
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        A.data[:] = 1
        deg = np.asarray(A.sum(1)).ravel()
        used = deg > 0
        Dinv = sp.diags(np.where(used, 1 / np.maximum(deg, 1), 0))
        L = sp.identity(n) - Dinv @ A
        L = L[used][:, :]
        # landmarks: on the stock head's render, the triangle under each one, and where the photo wants it
        rows, cols, vals, targets = [], [], [], []
        inner_set = set(map(tuple, np.sort(h.inner, 1)))
        # the eye and inner-lip landmarks hold the nearest skin the render shows (the eyelids' and lips' edges: on the
        # render those landmarks often fall on the eyeball or into the mouth)
        Rw = h.to_r(P[weld])
        surf_w = np.unique(tris)
        ui0 = np.clip(Rw[surf_w, 0].astype(int), 0, RS - 1)
        vi0 = np.clip(Rw[surf_w, 1].astype(int), 0, RS - 1)
        seen = np.abs(Rw[surf_w, 2] - h.r_depth[vi0, ui0]) < 0.25 * h.sc
        rim = surf_w[seen]
        rim_tree = cKDTree(Rw[rim, :2])
        # the eyelids' edges as the render shows them: skin right beside the eyeball
        eyeball = np.zeros((RS, RS), np.uint8)
        tri_ids = np.where(np.isin(np.arange(len(f["index"])), h.eye_tri_ids))[0]
        eyeball[np.isin(h.r_tri, tri_ids)] = 1
        near_eye = cv2.dilate(eyeball, np.ones((5, 5), np.uint8)) > 0
        lid = rim[near_eye[np.clip(Rw[rim, 1].astype(int), 0, RS - 1), np.clip(Rw[rim, 0].astype(int), 0, RS - 1)]]
        lid_tree = cKDTree(Rw[lid, :2]) if len(lid) else rim_tree
        if not len(lid):
            lid = rim
        rim_lm = set(EYE_A + EYE_B + LIPS_IN)
        k = 0
        for i in range(468):
            if i in rim_lm:
                eye = i in EYE_SET
                dd, j = (lid_tree if eye else rim_tree).query(self.s_pts[i, :2])
                if dd < 0.6 * h.sc:
                    rows.append(k); cols.append((lid if eye else rim)[j]); vals.append(RIM_W)
                    targets.append(self.resid[i] * RIM_W); k += 1
                continue
            u, v = int(self.s_pts[i, 0]), int(self.s_pts[i, 1])
            if not (0 <= u < RS and 0 <= v < RS):
                continue
            t = h.r_tri[v, u]
            if t < 0:
                continue
            tri = f["index"][t]
            if tuple(np.sort(tri)) in inner_set:
                continue
            for j in range(3):
                rows.append(k); cols.append(inv[tri[j]]); vals.append(h.r_bary[v, u, j])
            targets.append(self.resid[i])
            k += 1
        C = sp.coo_matrix((vals, (rows, cols)), shape=(k, n)).tocsr()
        d = h.from_r_delta(np.array(targets))
        d[:, 1] /= h.zmap[0]                                   # MediaPipe's depth units to the mesh's
        # what stays: away from the face's outline (in the frontal view), behind the face, and the neck's bottom
        R = h.to_r(P[weld])
        oval = poly_mask((RS, RS), self.s_pts[FACE_OVAL])
        dist = distance_transform_edt(1 - oval) / h.sc
        ui = np.clip(R[:, 0].astype(int), 0, RS - 1)
        vi = np.clip(R[:, 1].astype(int), 0, RS - 1)
        front = h.r_depth[vi, ui]
        behind = np.where(np.isfinite(front), (R[:, 2] - front) / h.sc, 99.0)
        zmin = P[:, 2].min()
        fixed = used & ((dist[vi, ui] > self.o.get("margin", 1.2)) | (behind > 3.0) | (P[weld, 2] < zmin + 3.0))
        Fm = sp.diags(fixed.astype(np.float64))
        lam, mu = 50.0, 1e4
        M = (L.T @ L + lam * (C.T @ C) + mu * Fm + 1e-6 * sp.identity(n)).tocsc()
        solve = spla.factorized(M)
        dw = np.stack([solve(lam * (C.T @ d[:, c])) for c in range(3)], 1)
        self.fit_err = float(np.sqrt(((C @ dw - d)[:, [0, 2]] ** 2).sum(1).mean()))   # cm, weighted rows
        dw[~used] = 0
        disp = dw[inv]
        if self.o.get("mouth_inside"):
            # (--mouth-inside) the surfaces inside the mouth (the gums with the teeth painted on them) move as a whole
            # with the lip in front of them, not bent along with the lips: bent, the row of teeth shows as fragments
            mw, up, lo, upper = self.mouth_verts()
            for sel, rim_ids in ((upper, up), (~upper, lo)):
                d0 = disp[rim_ids].mean(0)
                k_ = np.where(sel, mw, 0.0)[:, None]
                disp = disp * (1 - k_) + d0[None, :] * k_
            # and the lips' inner margins (where the stock faces paint the row of teeth that shows when talking) bent
            # smoothly across the mouth: each inner-lip landmark pulls the rim vertex nearest it, and neighbouring
            # ones can be pulled crosswise, which twists the painted teeth into a zigzag
            Pm = f["pos"]
            rimP = Pm[np.concatenate([up, lo])]
            yl, zc = float(rimP[:, 1].mean()), float(rimP[:, 2].mean())
            x0, xw = float(rimP[:, 0].mean()), float(np.abs(rimP[:, 0] - rimP[:, 0].mean()).max()) + 1.5
            band = (np.abs(Pm[:, 2] - zc) < 0.6) & (np.abs(Pm[:, 0] - x0) < xw) & (Pm[:, 1] > yl - 0.3) & (Pm[:, 1] < yl + 1.5)
            band &= np.isin(np.arange(len(Pm)), np.unique(h.outer))
            for side in (upper, ~upper):
                g = np.where(band & side)[0]
                if len(g) < 12:
                    continue
                xs = (Pm[g, 0] - x0) / xw
                A_ = np.stack([np.ones_like(xs), xs, xs ** 2, xs ** 3], 1)
                coef, *_ = np.linalg.lstsq(A_, disp[g], rcond=None)
                # (fully on the margins, easing out over the lips' faces and towards the corners)
                k_ = (1 - smoothstep(0.25, 0.6, np.abs(Pm[g, 2] - zc))) * (1 - smoothstep(0.75, 1.0, np.abs(xs)))
                disp[g] = disp[g] * (1 - k_[:, None]) + (A_ @ coef) * k_[:, None]
        # the eyes, teeth and tongue: each moves as a whole, as the surface round it moves
        iv = h.inner_verts
        dom = f["joints"][iv, np.argmax(f["weights"][iv], 1)]
        surf = np.unique(h.outer)
        tree = cKDTree(P[surf])
        # the irises say where the eyeballs go (in the face's plane; their depth as the skin round them)
        q = self.res["pts"][468:478]
        iris_photo = (self.s * (self.R @ q.T)).T + self.t
        iris_ph = [iris_photo[0], iris_photo[5]]
        iris_st = [h.lm[468], h.lm[473]]
        for j in np.unique(dom):
            g = iv[dom == j]
            _, nb = tree.query(P[g].mean(0), k=24)
            disp[g] = disp[surf[nb]].mean(0)
            jn = h.joint_names[j]
            if jn in ("Bip01_LEye", "Bip01_REye"):
                cu = h.to_r(P[g].mean(0)[None])[0, 0]
                e = int(np.argmin([abs(cu - x[0]) for x in iris_st]))
                dr = iris_ph[e] - iris_st[e]
                dc = h.from_r_delta(np.array([[dr[0], dr[1], 0.0]]))[0]
                disp[g, 0] = dc[0]
                disp[g, 2] = dc[2]
                # and a little further back than the skin round them, so the eyelids, now opened to the photo's
                # shape, still close over them in a blink rather than into them
                disp[g, 1] += EYE_BACK
        out = {"face": disp}
        # lashes and hair cards follow the skin nearest them
        for name, m in h.meshes.items():
            if name == "face":
                continue
            dd, nb = tree.query(m["pos"], k=6)
            wgt = 1 / np.maximum(dd, 0.05)
            out[name] = (disp[surf[nb]] * wgt[:, :, None]).sum(1) / wgt.sum(1, keepdims=True)
        self.disp = out
        return out

    # -------------------------------------------------------------------------------------------- the texture

    def bake(self):
        h, f, photo = self.h, self.h.face, self.photo
        H, W = photo.shape[:2]
        pts = self.res["pts"]
        Pd = f["pos"] + self.disp["face"]
        # into the photo: render frame -> photo pixels (inverse of the similarity)
        Rr = h.to_r(Pd)
        Rr[:, 2] = h.zmap[0] * Rr[:, 2] + h.zmap[1]          # the mesh's depth as MediaPipe measures it
        Pp = ((self.R.T @ (Rr - self.t).T) / self.s).T
        Nr = np.stack([f["normal"][:, 0], -f["normal"][:, 2], f["normal"][:, 1]], 1)
        Np = (self.R.T @ Nr.T).T
        # what the photo sees: the displaced head rasterised in the photo (at half size, for speed)
        # (the eyeballs too: the eyelids' insides behind them are not what the photo shows there)
        k = 0.5
        iv = h.inner_verts
        dom = f["joints"][iv, np.argmax(f["weights"][iv], 1)]
        eyev = set(iv[np.isin([h.joint_names[j] for j in dom], ["Bip01_LEye", "Bip01_REye"])].tolist())
        eyetris = np.array([t for t in h.inner if t[0] in eyev], np.int64).reshape(-1, 3)
        occ = np.concatenate([h.outer, eyetris])
        tb, ba = raster.rasterize(Pp[:, :2] * k, occ, int(W * k), int(H * k), depth=-Pp[:, 2])
        zbuf = np.where(tb >= 0, raster.interp(Pp[:, 2:3], occ, tb, ba)[:, :, 0], np.inf)
        # UV space: for each texel of the head (not the eyes or mouth inside), where it is
        uvp = f["uv"] * TEX
        ut, ub = raster.rasterize(uvp, h.outer, TEX, TEX)
        on = ut >= 0
        pp = raster.interp(Pp, h.outer, ut, ub)
        nn = raster.interp(Np, h.outer, ut, ub)
        nn /= np.maximum(np.linalg.norm(nn, axis=2, keepdims=True), 1e-9)
        # how squarely the photo saw each texel; below the nose it's let reach further round (to the jaw, where a
        # beard is)
        lowk = smoothstep(pts[2, 1], pts[13, 1], pp[:, :, 1])
        facing = smoothstep(0.3, 0.65, -nn[:, :, 2]) * (1 - lowk) + smoothstep(0.12, 0.42, -nn[:, :, 2]) * lowk
        xi = np.clip((pp[:, :, 0] * k).astype(int), 0, zbuf.shape[1] - 1)
        yi = np.clip((pp[:, :, 1] * k).astype(int), 0, zbuf.shape[0] - 1)
        vis = (pp[:, :, 2] <= zbuf[yi, xi] + 0.12 * h.sc / self.s).astype(np.float64)
        vis = cv2.GaussianBlur(vis, (0, 0), 1.0)
        # masks in the photo: inside the face's outline (a little in from it; above the eyes reaching on up the forehead
        # to the hairline), not the eyes, not an open mouth
        fw = np.linalg.norm(pts[454, :2] - pts[234, :2])              # the face's width in the photo
        cen = pts[168, :2]
        ov = pts[FACE_OVAL, :2].copy()
        top = max(cen[1] - ov[:, 1].min(), 1.0)
        t = np.clip((cen[1] - ov[:, 1]) / top, 0, 1)
        ov = cen + (ov - cen) * (1 + 0.25 * t ** 2)[:, None]
        oval_x = poly_mask((H, W), ov).astype(np.float32)
        oval = poly_mask((H, W), pts[FACE_OVAL]).astype(np.float32)
        tight = cv2.erode(oval, np.ones((3, 3), np.uint8), iterations=max(1, int(fw * 0.02)))
        loose = cv2.erode(oval, np.ones((3, 3), np.uint8), iterations=max(1, int(fw * 0.006)))
        low_y = smoothstep(pts[2, 1], pts[13, 1], np.arange(H, dtype=np.float32))[:, None]
        oval = cv2.GaussianBlur(tight * (1 - low_y) + loose * low_y, (0, 0), fw * 0.02)
        # the eyes, with their lash line and the lids' rims: there the head keeps its own detail (its lash line, the
        # lids' insides that show in a blink), in the photo's skin tone; the photo's own lash line seldom lands exactly
        # on the 3D lid's edge, and a stretched one reads as a second eye
        eyes = np.maximum(poly_mask((H, W), pts[EYE_A]), poly_mask((H, W), pts[EYE_B])).astype(np.float32)
        eyes = cv2.dilate(eyes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.016) + 1,) * 2))
        eyes = cv2.GaussianBlur(eyes, (0, 0), fw * 0.006)
        mouth = poly_mask((H, W), pts[LIPS_IN]).astype(np.float32)
        # (a little wider than the lips' inner edge: a sliver of the photo's teeth there would show when talking)
        mouth = cv2.dilate(mouth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.011) + 1,) * 2))
        mouth = cv2.GaussianBlur(mouth, (0, 0), fw * 0.004)
        pl = lin(photo.astype(np.float64) / 255)
        r = max(2, int(fw * 0.02))
        # skin by colour: near the skin's colour (lighter counts less than darker: a shiny forehead is still skin)
        lab = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
        slab = np.median(np.concatenate([lab[int(pts[i, 1]) - r:int(pts[i, 1]) + r, int(pts[i, 0]) - r:int(pts[i, 0]) + r].reshape(-1, 3) for i in SKIN_PROBES]), 0)
        dL = lab[:, :, 0] - slab[0]
        dl = np.sqrt(((lab[:, :, 1:] - slab[1:]) ** 2).sum(2) + (np.where(dL > 0, 0.15, 0.35) * dL) ** 2)
        skinlike = 1 - smoothstep(14, 26, dl)
        skinlike = cv2.GaussianBlur(skinlike.astype(np.float32), (0, 0), fw * 0.01)
        seg = landmarks.segment(photo, self.res["box"]) if self.o.get("segment", True) else None
        if seg is not None:
            # the face by the segmenter: its face skin (brows and a beard are face skin to it; hair, a hijab, a hat and
            # the background are not), and below the nose its hair too (a beard it calls hair), a little in from the edge
            below = smoothstep(pts[2, 1] - fw * 0.05, pts[2, 1] + fw * 0.05, np.arange(H, dtype=np.float32))[:, None]
            facem = np.clip(seg[:, :, 3] + seg[:, :, 1] * below, 0, 1)
            facem = cv2.erode(facem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.008) + 1,) * 2))
            facem = cv2.GaussianBlur(facem, (0, 0), fw * 0.008)
            wide = cv2.GaussianBlur(oval_x, (0, 0), fw * 0.03)
            # inside the face's own outline it's all face (eyes, brows, lashes too), unless the segmenter sees hair
            # above the nose (a fringe), a scarf or clothes, or the background there
            notface = np.clip(seg[:, :, 0] + seg[:, :, 4] + seg[:, :, 1] * (1 - below), 0, 1)
            hm = fw * 0.008 * float(self.o.get("hair_margin") or 1.0)   # how far from hair, a scarf or the background
            notface = cv2.GaussianBlur(cv2.dilate(notface, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(hm) + 1,) * 2)), (0, 0), hm)
            face_ok = np.clip(np.maximum(oval, facem * wide) * (1 - notface), 0, 1)
            self.seg_used = True
        else:
            # without the segmenter: above the brows only skin is the face (hair, a hijab or a hat is not); below them
            # everything is (a beard is). The brows, whole (heavy ones reach well above MediaPipe's brow points), too.
            brows = np.maximum(poly_mask((H, W), pts[BROW_A]), poly_mask((H, W), pts[BROW_B])).astype(np.float32)
            brows = cv2.GaussianBlur(cv2.dilate(brows, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fw * 0.025) + 1,) * 2)), (0, 0), fw * 0.01)
            brow_y = pts[BROWS, 1].min()
            yy = np.arange(H, dtype=np.float32)[:, None]
            upper = smoothstep(brow_y - fw * 0.01, brow_y - fw * 0.07, yy) * np.ones((1, W), np.float32)
            upper = upper * (1 - brows)
            face_ok = np.maximum(oval, cv2.GaussianBlur(oval_x, (0, 0), fw * 0.02) * upper) * (1 - upper * (1 - skinlike))
            self.seg_used = False
        holes = np.maximum(eyes, mouth)
        # the light is measured on the skin, its highlights included (not on the brows, lashes or a beard: dark)
        lit = smoothstep(slab[0] - 30, slab[0] - 15, lab[:, :, 0]).astype(np.float32)
        pl = delight(pl, pts, fw, np.maximum(oval, face_ok), lit, self.o)
        # the photo's skin: the median under the probes on the cheeks and forehead (after the shine is off)
        samples = np.concatenate([pl[int(pts[i, 1]) - r:int(pts[i, 1]) + r, int(pts[i, 0]) - r:int(pts[i, 0]) + r].reshape(-1, 3) for i in SKIN_PROBES])
        # (a little below the median by lightness: in a contrasty studio photo the probes catch the light, and the skin
        # as it reads overall is darker than its lit spots)
        # (over the face's whole skin, not only the probes on the cheeks and forehead, which catch the light)
        allskin = (face_ok > 0.8) & (skinlike > 0.8) & (holes < 0.05) & (oval > 0.5)
        if allskin.sum() > 500:
            samples = np.concatenate([samples, pl[allskin][::max(1, int(allskin.sum() // 20000))]])
        sy = samples @ np.array([0.2126, 0.7152, 0.0722])
        lo_, hi_ = np.percentile(sy, [25, 50])
        mid = (sy >= lo_) & (sy <= hi_)
        skin = samples[mid].mean(0) if mid.sum() > 20 else np.median(samples, 0)
        self.skin_photo = skin
        # rim light: a bright edge along the jaw and cheeks' outline (a studio's back lights) isn't the skin's colour
        oval_in = distance_transform_edt(poly_mask((H, W), pts[FACE_OVAL])).astype(np.float32)
        edge = (1 - smoothstep(fw * 0.05, fw * 0.13, oval_in)) * (oval_in > 0)
        edge = edge * smoothstep(pts[33, 1], pts[2, 1], np.arange(H, dtype=np.float32))[:, None]
        rim = smoothstep(1.2, 1.5, (pl @ np.array([0.2126, 0.7152, 0.0722])) / max(float(skin @ np.array([0.2126, 0.7152, 0.0722])), 1e-4)) * edge
        rim = cv2.GaussianBlur(cv2.dilate(rim.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), fw * 0.01)
        # the photo in the stock head's colours: its skin median becomes the stock texture's skin mean
        stock_skin = np.array(h.cat["head"]["skin"])
        ps = pl * (stock_skin / skin)
        # sample everything at the texels
        mx = pp[:, :, 0].astype(np.float32)
        my = pp[:, :, 1].astype(np.float32)
        col = cv2.remap(ps.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)
        okt = cv2.remap(face_ok.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        hol = cv2.remap(holes.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        rimt = cv2.remap(rim.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        skt = cv2.remap(skinlike.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        ovt = cv2.remap(oval.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
        inside = (mx >= 0) & (my >= 0) & (mx < W - 1) & (my < H - 1)
        # how far each texel can trust the photo: inside the face, seen squarely and not hidden, not an eye or the mouth
        zone = np.clip(np.where(on & inside, facing * okt, 0.0), 0, 1)
        wph = zone * vis * (1 - hol) * (1 - np.clip(rimt * 1.5, 0, 1))
        stock = lin(h.tex)
        # match the photo's colour to the stock skin's over the face, so the two meet without a step
        sel = (wph > 0.6) & (skt > 0.6)
        if sel.sum() < 500:
            sel = wph > 0.6
        if sel.sum() < 200:
            raise RuntimeError("too little of the photo's face lands on the head")
        # (to the stock head's skin colour as the page knows it, the catalog's mean, times FACE_GAIN: the page's gain is
        # skin / that mean, so every head's photo face comes out equally bright for the same skin colour. The stock
        # faces' own median over the face is 1.1-1.9 times that mean, which made some heads' photo faces far too light)
        col = col * (stock_skin * FACE_GAIN / np.maximum(np.median(col[sel], 0), 1e-4))
        if self.o.get("clean_stubble") and (self.look.get("beard") or "none") == "none":
            # (--clean-stubble: light, greyish stubble on the photo's lower cheeks, which the page's skin gain turns into
            # yellow patches) below the nose, outside the lips: the skin's own colour round it, a
            # third of its light and dark
            Yl = np.array([0.2126, 0.7152, 0.0722])
            wsk = ((wph > 0.5) & (skt > 0.5)).astype(np.float32)
            loc = masked_blur(col, wsk, 10)
            # (the skin round it without the light streaks themselves)
            loc = masked_blur(col, wsk * ((col @ Yl) < (loc @ Yl) * 1.02), 14)
            lipz = cv2.remap(cv2.dilate(poly_mask((H, W), pts[LIPS_OUT]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
            ky = np.where(on & inside, lowk * (1 - lipz), 0.0)
            yc, yo = col @ Yl, np.maximum(loc @ Yl, 1e-5)
            # (only where lighter than the skin round it: the dark stubble itself stays, and carries on into the stock
            # face's own past the photo without a seam)
            ky = ky * smoothstep(0.97, 1.07, cv2.GaussianBlur((yc / yo).astype(np.float32), (0, 0), 2.0))
            even_c = loc * np.clip(yc / yo, 0.5, 2.0)[:, :, None] ** 0.3
            col = col * (1 - ky[:, :, None]) + even_c * ky[:, :, None]
        if self.o.get("debug"):
            print("stock face median / catalog skin", np.round(np.median(stock[sel], 0) / stock_skin, 3))
        # the photo's tone relative to the stock skin's, smooth (its skin only: not brows, lips or a beard), spread
        # over the whole head and easing back to the stock's own towards the scalp, ears and neck: where the photo
        # can't be used (the lids' insides, the lash lines, the mouth's inside, the sides of the head) the head keeps
        # its own detail in the photo's tone
        wr = ((wph > 0.5) & (skt > 0.6)).astype(np.float32)
        s = 5
        gc = cv2.GaussianBlur((col * wr[:, :, None]).astype(np.float32), (0, 0), s)
        gs = cv2.GaussianBlur((stock * wr[:, :, None]).astype(np.float32), (0, 0), s)
        gw = cv2.GaussianBlur(wr, (0, 0), s)
        ratio = np.clip(gc / np.maximum(gs, 1e-4), 0.25, 4.0)
        ratio = pushpull(ratio, np.clip(gw * 3, 0, 1) * (gw > 0.05))
        # over the whole head (temples, cheeks' sides, ears, under the hair) down to the neck, which eases back to the
        # stock's own tone towards its bottom, where the body's neck meets it: so no step where the photo stops
        zt = raster.interp(f["pos"][:, 2:3], h.outer, ut, ub)[:, :, 0]
        zmin = float(f["pos"][:, 2].min())
        reach = np.where(on, smoothstep(zmin + 1.5, zmin + 6.0, zt), 0.0).astype(np.float32)
        near = cv2.GaussianBlur((zone > 0.3).astype(np.float32), (0, 0), 30)
        near = np.clip(near / max(float(near.max()), 1e-6) * 2.0, 0, 1)
        reach = np.maximum(reach, near)
        ratio = 1 + (ratio - 1) * reach[:, :, None]
        # and the stock skin's own patchy tone evened out round the face (some stock heads have a flat, lighter band
        # across the top of the forehead that would show as a step above the photo): its skin's broad tone, fine detail kept
        # (the skin by the stock head's own mask: m0's red; fair hair is as light as skin, so lightness can't tell)
        m0 = self.mask(0)
        Ys = stock @ np.array([0.2126, 0.7152, 0.0722])
        ys0 = float(np.median(Ys[sel]))
        wst = (on & (m0[:, :, 0] > 0.5) & (m0[:, :, 1] < 0.3) & (Ys > ys0 * 0.4) & (Ys < ys0 * 2.2)).astype(np.float32)
        even = np.clip(masked_blur(stock, wst, 40) / np.maximum(masked_blur(stock, wst, 6), 1e-4), 0.75, 1.35)
        even = 1 + (even - 1) * (cv2.GaussianBlur(wst, (0, 0), 3) * reach)[:, :, None]
        base = stock * even * ratio
        # the lips' insides (where the photo shows the mouth's inside; they show when talking): the stock's own, in the
        # photo's lip colour rather than its skin tone
        mth = np.where(on & inside, cv2.remap(mouth.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0), 0.0)
        lipm = np.clip(poly_mask((H, W), pts[LIPS_OUT]).astype(np.float32) - mouth, 0, 1)
        lipt = cv2.remap(lipm, mx, my, cv2.INTER_LINEAR, borderValue=0)
        sl, sm = (lipt > 0.8) & (wph > 0.6), mth > 0.8
        if sl.sum() > 30 and sm.sum() > 30:
            m = cv2.GaussianBlur(mth.astype(np.float32), (0, 0), 1.5)[:, :, None] * reach[:, :, None]
            if self.o.get("lip_line"):
                # (--lip-line: the photo's lip colour itself, a shade darker, with only the stock's light and dark: the
                # stock's own red there, scaled channel by channel, can come out as a bright orange line on some lips)
                Yl = np.array([0.2126, 0.7152, 0.0722])
                ys = stock @ Yl
                det = np.clip(ys / max(float(np.median(ys[sm])), 1e-4), 0.6, 1.4) ** 0.5
                fill = np.median(col[sl], 0)[None, None, :] * 0.8 * det[:, :, None]
            else:
                rl = np.clip(np.median(col[sl], 0) / np.maximum(np.median(stock[sm], 0), 1e-4), 0.1, 4.0)
                fill = stock * rl
            base = base * (1 - m) + fill * m
        # a beard: painted here, under the photo (which has its own beard on the front), where the page would paint
        # the stock one, its mask's blocky edge softened, so it fades out round the jaw instead of ending in steps
        beard_a = self.beard_paint(on)
        if beard_a is not None:
            paint, ba_ = beard_a
            base = base * (1 - ba_[:, :, None]) + paint * ba_[:, :, None]
        # the scalp's painted short hair (the band between the forehead and the hair) and the crown under the hair in
        # the hair's own colour: the stock paint there is skin-light, which the page's recolour turns into a grey band
        hair_t = None
        if seg is not None:
            # where the photo shows hair on the head (above the eyes; seen, and not edge-on): the hairline as the photo has it
            hp = np.clip(seg[:, :, 1] * (1 - below), 0, 1).astype(np.float32)
            hair_t = np.where(on & inside, cv2.remap(hp, mx, my, cv2.INTER_LINEAR, borderValue=0), 0.0) \
                * vis * smoothstep(0.15, 0.4, -nn[:, :, 2])
        scalp_a = self.scalp_paint(on, zone, zt, hair_t)
        if scalp_a is not None:
            paint, sa_ = scalp_a
            base = base * (1 - sa_[:, :, None]) + paint * sa_[:, :, None]
        # the photo where it can be trusted, the head's own detail in the photo's tone elsewhere
        wsm = cv2.GaussianBlur(wph.astype(np.float32), (0, 0), 1.0)
        out = pyramid_blend(base, col, wsm, levels=4)
        # the photo's own beard, where it shows (--photo-beard): its dark hair along the jaw and on the chin, which lies
        # mostly outside the face's outline and on the jaw's sides that the photo sees at a slant, painted in the beard's
        # colour over everything else (see photo_beard)
        pbeard = self.photo_beard(lab, slab, pts, fw, seg, mx, my, on & inside, nn, vis) \
            if float(self.o.get("photo_beard") or 0) > 0 else None
        if pbeard is not None:
            paint, pb = pbeard
            out = out * (1 - pb[:, :, None]) + paint * pb[:, :, None]
        out = np.where(on[:, :, None], out, stock)
        # (--mouth-inside) the head's surfaces behind the lips (gums, the mouth's lining; the photo never sees them) as
        # the stock face has them: else the photo's tone spread over the head can lift their dark red to near white,
        # which shows as bright fragments between the lips when talking
        mins = self.mouth_inside(ut, ub) if self.o.get("mouth_inside") else None
        if mins is not None:
            out = out * (1 - mins[:, :, None]) + stock * mins[:, :, None]
        # alpha: where the page mustn't paint the stock face's brows, lips, lid colour and beard: the whole face, the
        # lids (all of them, the parts that show in a blink too) and the mouth's inside
        lw = np.zeros(len(f["pos"]))
        lid_joints = [i for i, n in enumerate(h.joint_names) if "EyeBlink" in n]
        for c in range(f["joints"].shape[1]):
            lw += np.where(np.isin(f["joints"][:, c], lid_joints), f["weights"][:, c], 0)
        lidt = raster.interp(lw[:, None], h.outer, ut, ub)[:, :, 0]
        # the lids' insides (hidden while the eyes are open; the closed lid in a blink): the skin round the eye, smooth
        # and a shade darker (the stock face paints them red, and its texture there stretches into streaks as they close)
        lidm = np.where(on & inside, smoothstep(0.02, 0.12, lidt) * np.clip(1 - vis, 0, 1), 0.0)
        near_eye = cv2.dilate((lidt > 0.01).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        src = ((wph > 0.7) & (skt > 0.5) & near_eye).astype(np.float64)
        if src.sum() < 20:
            src = ((wph > 0.7) & (skt > 0.5)).astype(np.float64)
        fill = pushpull(out, src)
        # (plain: the stock texture's grain stretches into streaks on a closed lid)
        out = out * (1 - lidm[:, :, None]) + fill * 0.93 * lidm[:, :, None]
        alpha = np.maximum(zone, np.where(on & inside, np.maximum(smoothstep(0.02, 0.2, lidt), hol * ovt), 0.0))
        if beard_a is not None:
            # where the beard is painted here, the page paints no stock beard of its own
            alpha = np.maximum(alpha, np.clip(beard_a[1] * 4, 0, 1))
        if scalp_a is not None:
            alpha = np.maximum(alpha, scalp_a[1])
        if pbeard is not None:
            alpha = np.maximum(alpha, np.clip(pbeard[1] * 4, 0, 1))
        if mins is not None:
            alpha = alpha * (1 - mins)
        # the eyes' irises in the photo's own eye colour (the page leaves them as baked)
        out = self.iris(out)
        # texels between the head's pieces in the texture (a slit up the forehead on some heads) take the nearest
        # piece's colour and alpha: filtering and mipmaps at a seam would otherwise pull in alpha 0 (the stock paint)
        alpha = self.gutter(alpha[:, :, None], on)[:, :, 0]
        alpha = np.clip(cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 1.5), 0, 1)
        alpha = np.where(on, alpha, self.gutter(alpha[:, :, None], on)[:, :, 0])
        out = self.gutter(out, on)
        self.rgb = srgb(out)
        self.alpha = np.clip(alpha, 0, 1)
        if self.o.get("debug"):
            self.dbg = dict(ratio=ratio, even=even, base=base, reach=reach, wph=wph, zone=zone, stock=stock, col=col,
                            scalp=scalp_a[1] if scalp_a is not None else zone * 0, hair_t=hair_t if hair_t is not None else zone * 0)
        self.skin_photo = skin
        return self.rgb, self.alpha

    def gutter(self, img, on, reach=24):
        """img with the texels off the head's surface (and off its eyes, teeth and tongue) within `reach` of it set to
        the nearest surface texel's value."""
        if not hasattr(self, "_gut"):
            h, f = self.h, self.h.face
            allt, _ = raster.rasterize(f["uv"] * TEX, f["index"], TEX, TEX)
            d_on, (iy, ix) = distance_transform_edt(~on, return_indices=True)
            d_in = distance_transform_edt(~((allt >= 0) & ~on))
            self._gut = ((allt < 0) & (d_on <= reach) & (d_on < d_in), iy, ix)
        m, iy, ix = self._gut
        out = img.copy()
        out[m] = img[iy[m], ix[m]]
        return out

    def mask(self, k):
        """The stock head's recolour mask m<k> (float RGB, TEX x TEX)."""
        m = np.asarray(Image.open(LIVE / "people" / f"{self.h.id}-head-m{k}.png").convert("RGB")).astype(np.float32) / 255
        return cv2.resize(m, (TEX, TEX), interpolation=cv2.INTER_AREA) if m.shape[:2] != (TEX, TEX) else m

    def to_stock(self, c):
        """A colour (linear) as it must be baked under the photo, where the page multiplies by skin / stock skin."""
        return c * (np.array(self.h.cat["head"]["skin"]) / np.maximum(self.skin_photo / RENDER_GAIN, 1e-4))

    def scalp_paint(self, on, zone, zt, hair_t=None):
        """(colour, weight): the stock scalp-hair paint (m0's green) and the crown above the photo's forehead (under the
        hair) in the hair colour, or None (shaved, a head covering, or no hair)."""
        lk = self.look
        if lk.get("hair") == "bald" or (lk.get("cover") or "none") != "none" or lk.get("hat") in ("ghutra", "shemagh") \
                or self.h.cat["head"].get("covered"):
            return None
        m0 = self.mask(0)
        top = (zone > 0.5) & on
        if top.sum() < 100:
            return None
        zf = float(np.percentile(zt[top], 97))                 # the top of the photo's forehead
        g = cv2.GaussianBlur(m0[:, :, 1], (0, 0), 2.0)
        crown = m0[:, :, 0] * smoothstep(zf + 0.5, zf + 2.5, zt)
        w = np.maximum(smoothstep(0.05, 0.6, g), crown)
        if hair_t is not None:
            # (only from the forehead's top up: lower down, hair hanging beside the face isn't on the head's skin)
            w = np.maximum(w, smoothstep(0.3, 0.7, hair_t) * smoothstep(zf - 4.0, zf - 2.5, zt))
        # small islands of skin paint left inside the hair (some heads' temples) closed over
        wc = cv2.morphologyEx(np.clip(w, 0, 1).astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        w = np.maximum(w, cv2.GaussianBlur(wc, (0, 0), 3) * (1 - smoothstep(0.05, 0.3, zone)))
        w = np.clip(w, 0, 1) * (1 - smoothstep(0.15, 0.6, zone))
        w = np.where(on, w, 0.0).astype(np.float32)
        hexc = (lk.get("colors") or {}).get("hair")
        tgt = lin(np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255) if hexc else np.array(self.h.cat["head"].get("hair") or [0.02, 0.012, 0.008])
        stock = lin(self.h.tex)
        L = stock @ np.array([0.2126, 0.7152, 0.0722])
        grain = np.clip(L / np.maximum(cv2.GaussianBlur(L.astype(np.float32), (0, 0), 4), 1e-4), 0.75, 1.3)
        return self.to_stock(tgt[None, None, :] * grain[:, :, None]), w

    def beard_paint(self, on):
        """(colour, weight) of the companion's beard painted over the head (linear, in the stock face's colours, as the
        page's skin recolour expects under the photo), or None without a beard. As the page paints it (person-build.js:
        moustache m2.r, beard m2.g from lo to hi), with the masks' edges blurred."""
        beard = self.look.get("beard") or "none"
        if beard == "none" or self.look.get("frame") == "female":
            return None
        h = self.h
        m2 = self.mask(2)
        sig = 12.0
        mr = cv2.GaussianBlur(m2[:, :, 0], (0, 0), sig)
        mg = cv2.GaussianBlur(m2[:, :, 1], (0, 0), sig)
        stubble = beard == "stubble"
        amt = 0.4 if stubble else 0.88
        w = np.clip(mr * 1.15, 0, 1)
        if beard != "moustache":
            lo, hi = (0.68, 0.8) if beard == "goatee" else (0.1, 0.35)
            w = np.maximum(w, smoothstep(lo - 0.05, hi + 0.05, mg))
        w = np.where(on, w * amt, 0.0).astype(np.float32)
        if w.max() <= 0.01:
            return None
        c = self.look.get("colors", {})
        hexc = c.get("beard") or c.get("hair") or "#1a120c"
        tgt = lin(np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255)
        stock = lin(h.tex)
        Y = np.array([0.2126, 0.7152, 0.0722])
        ss = np.array(h.cat["head"]["skin"])
        rl = stock @ Y / max(float(ss @ Y), 1e-3)
        paint = tgt[None, None, :] * np.clip(1 + (rl - 1) * 0.45, 0.45, 1.5)[:, :, None]
        return self.to_stock(paint), w

    def mouth_verts(self):
        """Per vertex of the head, how far it is inside the mouth (0..1): hidden on the frontal render (closed-mouthed;
        the cheeks beside the mouth are behind the lips too, but seen), behind the lips' inner edge (the stock render's
        inner-lip landmarks) by half a centimetre (0) to a centimetre (1), and within the mouth's width and height and
        3 cm of the lips (the gums with the teeth painted on, the mouth's lining). Also which lip each one goes with:
        (weights, rim displacement index sets for the upper and lower lip as welded positions, upper?)."""
        h, f = self.h, self.h.face
        P = f["pos"]
        lm = h.lm
        surf = np.unique(h.outer)
        R = h.to_r(P[surf])
        seen = np.abs(R[:, 2] - h.r_depth[np.clip(R[:, 1].astype(int), 0, RS - 1), np.clip(R[:, 0].astype(int), 0, RS - 1)]) < 0.25 * h.sc
        tree = cKDTree(R[seen, :2])
        _, up = tree.query(lm[[13, 82, 312, 81, 311], :2])
        _, lo = tree.query(lm[[14, 87, 317, 178, 402], :2])
        up, lo = surf[seen][up], surf[seen][lo]
        rimP = P[np.concatenate([up, lo])]
        yl, zc = float(rimP[:, 1].mean()), float(rimP[:, 2].mean())
        xw = abs(lm[308, 0] - lm[78, 0]) / 2 / h.sc
        x0 = (lm[[78, 308], 0].mean() - RS / 2) / h.sc
        Ra = h.to_r(P)
        hid = np.abs(Ra[:, 2] - h.r_depth[np.clip(Ra[:, 1].astype(int), 0, RS - 1), np.clip(Ra[:, 0].astype(int), 0, RS - 1)]) >= 0.25 * h.sc
        box = (np.abs(P[:, 0] - x0) < xw + 1.0) & (np.abs(P[:, 2] - zc) < 2.5) & (P[:, 1] < yl + 3.0)
        ov = np.zeros(len(P), bool)
        ov[surf] = True
        w = np.where(hid & box & ov, smoothstep(yl + 0.5, yl + 1.0, P[:, 1]), 0.0)
        upper = P[:, 2] > zc
        return w, up, lo, upper

    def mouth_inside(self, ut, ub):
        """How much each texel is on the head's surface inside the mouth (0..1, see mouth_verts)."""
        w = self.mouth_verts()[0]
        t = raster.interp(w[:, None], self.h.outer, ut, ub)[:, :, 0]
        t = np.where(ut >= 0, smoothstep(0.2, 0.6, t), 0.0)
        return t.astype(np.float32) if t.max() > 0 else None

    def photo_beard(self, lab, slab, pts, fw, seg, mx, my, ok, nn, vis):
        """(colour, weight) of the photo's own beard on the head (`--photo-beard`, its strength), or None. The beard is
        the hair much darker than the skin below the nose, along and outside the jaw's outline (a chinstrap beard lies
        mostly outside MediaPipe's face outline, which the bake otherwise leaves out, and on the jaw's sides that the
        photo sees at a slant), not the lips, nostrils, clothes or background. It is painted in the companion's beard
        colour with the photo's own grain, strongly enough that the page's skin recolour keeps it dark."""
        beard = self.look.get("beard") or "none"
        if beard == "none" or self.look.get("frame") == "female":
            return None
        H, W = lab.shape[:2]
        L = lab[:, :, 0]
        dark = 1 - smoothstep(slab[0] - 60, slab[0] - 35, L)
        yy = np.arange(H, dtype=np.float32)[:, None]
        # below the nose (its nostrils are dark too), within a band round the face's outline down past the chin
        oval = poly_mask((H, W), pts[FACE_OVAL]).astype(np.uint8)
        # (outside the face's outline from a little higher, easing in: the sideburns run up to the ears)
        ov_s = cv2.GaussianBlur(oval.astype(np.float32), (0, 0), fw * 0.02)
        below = smoothstep(pts[2, 1] + fw * 0.01, pts[2, 1] + fw * 0.04, yy) * ov_s \
            + smoothstep(pts[2, 1] - fw * 0.1, pts[2, 1], yy) * (1 - ov_s)
        k = 2 * int(fw * 0.2) + 1
        band = cv2.GaussianBlur(cv2.dilate(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32), (0, 0), fw * 0.02)
        lips = poly_mask((H, W), pts[LIPS_OUT]).astype(np.uint8)
        k = 2 * int(fw * 0.015) + 1
        lips = cv2.GaussianBlur(cv2.dilate(lips, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32), (0, 0), fw * 0.006)
        m = dark * below * band * (1 - lips)
        if seg is not None:
            k = 2 * int(fw * 0.01) + 1
            off = cv2.dilate(np.clip(seg[:, :, 0] + seg[:, :, 4], 0, 1).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            m = m * (1 - off)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, fw * 0.003))
        if float(m.sum()) < (fw * 0.05) ** 2:
            return None
        # a beard has depth the head hasn't: in the photo it reaches out past the jaw and chin, which the head's
        # outline (the photo's face outline) never shows from the front. So the beard just outside the outline is
        # carried on inside it, `band_in` of the face's width deep, fading in: the chinstrap and the beard under the
        # chin come onto the jaw's and chin's front, as they read in the photo
        band_in = 0.09
        din, (iy, ix) = distance_transform_edt(oval, return_indices=True)
        k = 2 * int(fw * 0.06) + 1
        mo = cv2.dilate((m * (1 - oval)).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        Y = lin(L / 255.0).astype(np.float32)
        # (the beard's lightness carried in with it: the darkest nearby)
        Yo = cv2.erode(np.where(m > 0.5, Y, 1.0).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        Yo = np.where(Yo < 1.0, Yo, Y)
        carried = mo[iy, ix] * (1 - smoothstep(fw * band_in * 0.55, fw * band_in, din)) * (oval > 0)
        carried = cv2.GaussianBlur(carried.astype(np.float32), (0, 0), fw * 0.006)
        Y = np.where(carried > m, Yo[iy, ix], Y)
        m = np.maximum(m, carried)
        if self.o.get("debug"):
            self.dbg_beard = m
        # the photo's grain in the beard: its lightness against the beard's own, smoothed
        ref = cv2.GaussianBlur((Y * m).astype(np.float32), (0, 0), fw * 0.03) / np.maximum(cv2.GaussianBlur(m, (0, 0), fw * 0.03), 1e-4)
        grain = np.clip(Y / np.maximum(ref, 1e-5), 0.5, 1.8) ** 0.6
        mt = cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderValue=0)
        gt = cv2.remap(grain.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=1)
        # seen by the photo, even at a slant (the jaw's sides and the chin's front)
        seen = smoothstep(0.02, 0.2, -nn[:, :, 2]) * vis
        w = np.where(ok, np.clip(mt * 1.25, 0, 1) * seen, 0.0) * float(self.o["photo_beard"])
        w = np.clip(w, 0, 1).astype(np.float32)
        c = self.look.get("colors", {})
        hexc = c.get("beard") or c.get("hair") or "#1a120c"
        tgt = lin(np.array([int(hexc[i:i + 2], 16) for i in (1, 3, 5)]) / 255)
        # (a shade darker than the measured beard colour, which is a mean over the beard with the skin showing through
        # it: the beard itself, as it reads against the skin, is darker; and the page's light falls off under the jaw)
        paint = tgt[None, None, :] * gt[:, :, None] * 0.75
        return self.to_stock(paint), w

    def iris(self, out):
        """The irises on the eyes' texture recoloured to the photo's eye colour (measured inside the photo's irises),
        keeping the texture's own pattern, its dark rim and the pupil."""
        h, f, photo, pts = self.h, self.h.face, self.photo, self.res["pts"]
        if len(pts) < 478:
            return out
        # the photo's iris colour: inside each iris (not the pupil, not the highlights or the lids' shadow)
        pl = lin(photo.astype(np.float64) / 255)
        H, W = photo.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        samples = []
        for c0, eye in ((468, EYE_A), (473, EYE_B)):
            cen = pts[c0, :2]
            rad = float(np.mean([np.linalg.norm(pts[c0 + k, :2] - cen) for k in range(1, 5)]))
            if rad < 3:
                continue
            x0, x1 = int(cen[0] - rad - 2), int(cen[0] + rad + 3)
            y0, y1 = int(cen[1] - rad - 2), int(cen[1] + rad + 3)
            sub = (slice(max(0, y0), min(H, y1)), slice(max(0, x0), min(W, x1)))
            d = np.hypot(xx[sub] - cen[0], yy[sub] - cen[1]) / rad
            opening = poly_mask((H, W), pts[eye])[sub] > 0
            sel = (d > 0.4) & (d < 0.9) & opening
            if sel.sum() > 10:
                samples.append(pl[sub][sel])
        if not samples:
            return out
        smp = np.concatenate(samples)
        Y = np.array([0.2126, 0.7152, 0.0722])
        ly = smp @ Y
        lo_, hi_ = np.percentile(ly, [20, 80])
        smp = smp[(ly >= lo_) & (ly <= hi_)]
        if len(smp) < 10:
            return out
        target = smp.mean(0) / RENDER_GAIN
        self.eyes = target
        # the irises on the texture: round the pupil (where the most forward point of each eyeball maps), the dark
        # disc inside the white
        P = f["pos"]
        tris = f["index"][h.eye_tri_ids]
        eut, _ = raster.rasterize(f["uv"] * TEX, tris, TEX, TEX)
        eye_on = eut >= 0
        if eye_on.sum() < 50:
            return out
        stock = lin(h.tex)
        lum = stock @ Y
        sclera = float(np.percentile(lum[eye_on], 85))
        dark = eye_on & (lum < 0.5 * sclera)
        ev = np.unique(tris)
        res = out.copy()
        done = []
        for side in (1, -1):
            vs = ev[P[ev, 0] * side > 0]
            if not len(vs):
                continue
            v = vs[np.argmin(P[vs, 1])]                       # the most forward point (the face looks down -y)
            cu, cv = f["uv"][v] * TEX
            if any(abs(cu - a) < 3 and abs(cv - b) < 3 for a, b in done):
                continue                                      # both eyes on one iris in the texture
            done.append((cu, cv))
            n, lab = cv2.connectedComponents(dark.astype(np.uint8))
            k = lab[int(np.clip(cv, 0, TEX - 1)), int(np.clip(cu, 0, TEX - 1))]
            if k == 0:
                continue
            blob = lab == k
            R = np.sqrt(blob.sum() / np.pi)
            if not (3 <= R <= 120):
                continue
            ty, tx = np.mgrid[0:TEX, 0:TEX]
            dd = np.hypot(tx - cu, ty - cv)
            w = (1 - smoothstep(R * 0.95, R * 1.15, dd)) * eye_on
            Li = float(np.mean(lum[blob & (dd > 0.35 * R)])) if (blob & (dd > 0.35 * R)).any() else float(lum[blob].mean())
            col = target[None, None, :] * np.clip((lum / max(Li, 1e-4)) ** 0.85, 0.05, 2.5)[:, :, None]
            res = res * (1 - w[:, :, None]) + col * w[:, :, None]
        return res

    def write(self):
        OUT.mkdir(parents=True, exist_ok=True)
        rgba = np.dstack([self.rgb, self.alpha])
        tmp = OUT / f".{self.slug}.webp.tmp"
        Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(tmp, "WEBP", quality=self.o.get("quality", 80), method=6, exact=True)
        os.replace(tmp, OUT / f"{self.slug}.webp")
        names = [n for n in ("face", "lashes", "hair") if n in self.disp]
        arr = np.concatenate([self.disp[n] for n in names]).reshape(-1)
        q = np.clip(np.round(arr / STEP), -32767, 32767).astype("<i2")
        tmp = OUT / f".{self.slug}.bin.tmp"
        tmp.write_bytes(q.tobytes())
        os.replace(tmp, OUT / f"{self.slug}.bin")
        f = self.h.face
        # where the eyes are now (rig metres), for glasses: the catalog's eyes moved as the eye vertices moved
        eyes = []
        for side in (1, -1):
            sel = (f["pos"][:, 0] * side > 0) & np.isin(np.arange(len(f["pos"])), self.h.inner_verts)
            dm = self.disp["face"][sel].mean(0) if sel.any() else np.zeros(3)
            eyes.append([round(dm[0] / 100, 5), round(dm[2] / 100, 5), round(-dm[1] / 100, 5)])
        # how much taller the eye openings are than the stock face's: the blink must close that much further
        q = self.res["pts"][:468]
        qf = (self.s * (self.R @ q.T)).T + self.t
        lm = self.h.lm
        op = lambda P: np.mean([np.linalg.norm(P[159, :2] - P[145, :2]), np.linalg.norm(P[386, :2] - P[374, :2])])
        blink = float(np.clip(op(qf) / max(op(lm), 1e-6), 0.8, 2.0))
        # the companion's skin colour for the page (look.colors.skin, which the neck and hands share too): the photo's
        # skin, less what the page's lights add (measured on the page: a lit face comes out about RENDER_GAIN brighter)
        skin = "#" + "".join(f"{int(round(c * 255)):02x}" for c in srgb(self.skin_photo / RENDER_GAIN))
        return {"face": self.h.id, "tex": f"faces3d/{self.slug}.webp", "skin": skin, "blink": round(blink, 3), "shape": f"faces3d/{self.slug}.bin",
                "meshes": {n: len(self.h.meshes[n]["pos"]) for n in names}, "step": STEP, "eyeShift": eyes}


def masked_blur(x, w, sig):
    """Gaussian average of x where w is (x: (H, W) or (H, W, C))."""
    w = w.astype(np.float32)
    if x.ndim == 3:
        num = cv2.GaussianBlur((x * w[:, :, None]).astype(np.float32), (0, 0), sig)
        return num / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-6)[:, :, None]
    return cv2.GaussianBlur((x * w).astype(np.float32), (0, 0), sig) / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-6)


def delight(pl, pts, fw, oval, skinlike, o):
    """The photo's own lighting taken off its face (linear RGB): the page lights the head itself.

    1. shine: what a pixel has on top of the skin colour near it, in white, is the light's reflection;
    2. broad light and shade (measured on the skin only: a beard or the brows are dark, not in shadow);
    3. highlights smaller than that (a glossy forehead, the bridge of the nose) pressed down to the skin round them,
       their colour too (taking the white off a highlight leaves it too saturated)."""
    sat = (pl.max(2) - pl.min(2)) / np.maximum(pl.max(2), 1e-4)
    ws = (sat ** 2 * oval).astype(np.float32)
    # the skin's colour near each pixel (where there is little skin to go by, the face's overall skin colour)
    num = cv2.GaussianBlur((pl * ws[:, :, None]).astype(np.float32), (0, 0), fw * 0.05)
    den = cv2.GaussianBlur(ws, (0, 0), fw * 0.05)
    ref = float(np.median(den[oval > 0.5])) if (oval > 0.5).any() else float(den.max())
    glob = (pl * ws[:, :, None]).reshape(-1, 3).sum(0) / max(float(ws.sum()), 1e-6)
    e = 0.3 * max(ref, 1e-6)
    cl = (num + e * glob) / (den + e)[:, :, None]
    cl = cl / np.maximum(np.linalg.norm(cl, axis=2, keepdims=True), 1e-6)
    one = np.ones(3) / np.sqrt(3)
    cc = (cl * one).sum(2)
    pc = (pl * cl).sum(2)
    p1 = (pl * one).sum(2)
    det = np.maximum(1 - cc ** 2, 1e-4)
    spec = np.clip((p1 - cc * pc) / det, 0, None)
    # only where the skin is brighter than round it (elsewhere a skin a little less saturated than its neighbours
    # would lose white it hasn't got, and turn grey-blue), and never more than its darkest channel has
    Y = np.array([0.2126, 0.7152, 0.0722])
    wsk = (oval * skinlike).astype(np.float32)
    lum = pl @ Y
    # the highlights, as the photo has them (small bright spots on the skin: their colour is the light's, not the skin's)
    hl = smoothstep(1.0, 1.15, cv2.GaussianBlur(lum.astype(np.float32), (0, 0), max(1.0, fw * 0.006)) / np.maximum(masked_blur(lum, wsk, fw * 0.03), 1e-5)) * np.clip(oval * skinlike * 1.5, 0, 1)
    bright = smoothstep(1.0, 1.15, lum / np.maximum(masked_blur(lum, wsk, fw * 0.05), 1e-5))
    spec = np.minimum(spec * bright, pl.min(2) * np.sqrt(3) * 0.8)
    pl = np.clip(pl - (o.get("shine", 0.0) * spec)[:, :, None] * one, 0, None)
    lum = pl @ Y
    low = masked_blur(lum, wsk, fw * o.get("delight_scale", 0.08))
    med = np.median(lum[wsk > 0.5]) if (wsk > 0.5).sum() > 100 else float(lum.mean())
    flat = np.clip((med / np.maximum(low, 1e-4)) ** o.get("delight", 1.0), 0.6, 1.6)
    pl = pl * flat[:, :, None]
    lum = pl @ Y
    mid = masked_blur(lum, wsk, fw * 0.03)
    # (measured a little blurred: the skin's pores and grain stay as they are, only the sheen over them is pressed)
    rr = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), max(1.0, fw * 0.006)) / np.maximum(mid, 1e-5)
    k0 = 1.04
    comp = np.where(rr > k0, (k0 + (rr - k0) * 0.3) / np.maximum(rr, 1e-5), 1.0)
    comp = 1 + (comp - 1) * np.clip(oval * skinlike * 1.5, 0, 1)
    pl = pl * comp[:, :, None]
    s = pl.sum(2, keepdims=True)
    chroma = pl / np.maximum(s, 1e-5)
    lc = masked_blur(chroma, wsk * (1 - hl), fw * 0.04)
    t = (np.maximum(hl, smoothstep(1.0, 1.15, rr) * np.clip(oval * skinlike * 1.5, 0, 1)) * 0.85)[:, :, None]
    chroma = chroma * (1 - t) + lc * t
    # broad colour casts (shadows go cool, the light's side warm): each part of the face to the skin's overall hue
    broad = masked_blur(chroma, wsk, fw * o.get("delight_scale", 0.08))
    whole = np.median(chroma[wsk > 0.5], 0) if (wsk > 0.5).sum() > 100 else chroma.reshape(-1, 3).mean(0)
    cast = np.clip(whole / np.maximum(broad, 1e-4), 0.7, 1.4)
    cast = 1 + (cast - 1) * np.clip(oval * 1.5, 0, 1)[:, :, None]
    chroma = chroma * cast
    chroma = chroma / np.maximum(chroma.sum(2, keepdims=True), 1e-5)
    # no part of the skin (lit eyelid shimmer, a flushed patch) much more saturated than the skin as a whole: under the
    # page's lights it turns to bright paint. Not the lips, which are their own colour.
    grey = np.full(3, 1 / 3)
    lim = 1.2 * max(float(np.linalg.norm(whole - grey)), 0.02)
    dev = np.linalg.norm(chroma - grey, axis=2)
    k = np.minimum(1.0, lim / np.maximum(dev, 1e-6))
    H, W = pl.shape[:2]
    lips = cv2.GaussianBlur(poly_mask((H, W), pts[LIPS_OUT]).astype(np.float32), (0, 0), fw * 0.01)
    k = 1 + (k - 1) * np.clip(oval * 1.5, 0, 1) * (1 - lips)
    chroma = grey + (chroma - grey) * k[:, :, None]
    return np.clip(chroma * s, 0, None)


def pushpull(img, w, eps=1e-3):
    """Fill where w is low from where it is high: averages pulled down a pyramid, then pushed back up into the gaps."""
    levels = []
    c, ww = (img * w[:, :, None]).astype(np.float32), w.astype(np.float32)
    while min(ww.shape) > 1:                                 # down to one texel, so every gap gets a value
        levels.append((c, ww))
        c = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        ww = cv2.resize(ww, (ww.shape[1] // 2, ww.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cur = c / np.maximum(ww, eps)[:, :, None]
    for c, ww in reversed(levels):
        up = cv2.resize(cur, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = c / np.maximum(ww, eps)[:, :, None]
        a = np.clip(ww, 0, 1)[:, :, None]
        cur = own * a + up * (1 - a)
    return cur


def pyramid_blend(a, b, m, levels=6):
    """Laplacian pyramid blend of images a (where m=0) and b (where m=1): seams spread over each band's own scale."""
    def gp(x):
        out = [x.astype(np.float32)]
        for _ in range(levels):
            out.append(cv2.pyrDown(out[-1]))
        return out

    def lp(g):
        out = []
        for i in range(levels):
            up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
            out.append(g[i] - up)
        out.append(g[-1])
        return out

    # where b has no weight its values are meaningless: fill them with a so they don't bleed in
    bf = b * m[:, :, None] + a * (1 - m[:, :, None])
    la, lb = lp(gp(a)), lp(gp(bf))
    gm = gp(m)
    res = None
    for i in range(levels, -1, -1):
        mm = gm[i][:, :, None]
        layer = la[i] * (1 - mm) + lb[i] * mm
        res = layer if res is None else cv2.pyrUp(res, dstsize=(layer.shape[1], layer.shape[0])) + layer
    return np.clip(res, 0, 1)


# ------------------------------------------------------------------------------------------------ preview


def preview(fit, path, qa_img=None):
    """Photo crop | stock head | fitted head with the bake, frontal and unlit | the lit render the checks looked at
    (a quick check before the browser)."""
    h = fit.h
    f = h.face

    def draw(P, tex):
        R = h.to_r(P)
        tb, ba = raster.rasterize(R[:, :2], f["index"], RS, RS, depth=-R[:, 2])
        uv = raster.interp(f["uv"], f["index"], tb, ba)
        ok = tb >= 0
        img = np.ones((RS, RS, 3))
        u = np.clip((uv[ok, 0] * TEX).astype(int), 0, TEX - 1)
        v = np.clip((uv[ok, 1] * TEX).astype(int), 0, TEX - 1)
        img[ok] = tex[v, u]
        return img

    # the photo, aligned to the render's frame
    M = (fit.s * fit.R)[:2, :2]
    A = np.hstack([M, fit.t[:2, None]])
    crop = cv2.warpAffine(fit.photo, A, (RS, RS), borderValue=(255, 255, 255)).astype(np.float64) / 255
    # a stock-coloured texture of the companion's skin, as the page shows it (skin recolour)
    skin_t = lin(np.array([int(fit.look["colors"]["skin"][i:i + 2], 16) for i in (1, 3, 5)]) / 255)
    gain = skin_t / np.array(h.cat["head"]["skin"])
    before = draw(f["pos"], srgb(lin(h.tex) * gain))
    after = draw(f["pos"] + fit.disp["face"], srgb(lin(fit.rgb) * gain))
    parts = [crop, before, after] + ([qa_img.astype(np.float64) / 255] if qa_img is not None else [])
    out = np.concatenate(parts, 1)
    Image.fromarray((out * 255).astype(np.uint8)).save(path)


# ------------------------------------------------------------------------------------------------ main


_heads = {}

# What a companion's result must pass to be used (else they keep the stock face; see the log)
MAX_TURN = 0.35        # rad: a photo's face turned (yaw or pitch) further than this can't be baked well
MAX_FIT_ERR = 0.15     # cm: how far the fitted face's landmarks may miss the photo's
MAX_CLIPPED = 0.12     # the share of landmarks that wanted to move further than the fit allows (a very different face)
MAX_QA_ERR = 0.09      # the fitted, baked head's own landmarks against the photo's (mean, in eye distances)


def turn_of(R):
    """Yaw, pitch and roll (rad) of the rotation taking the photo's face to the frontal render's."""
    yaw = np.arctan2(R[0, 2], R[2, 2])
    pitch = np.arctan2(-R[1, 2], np.hypot(R[0, 2], R[2, 2]))
    roll = np.arctan2(R[1, 0], R[1, 1])
    return float(yaw), float(pitch), float(roll)


def quality(fit):
    """Checks of a finished fit: the fitted head, with its baked texture, rendered and looked at again by the
    landmarker (its landmarks should sit where the photo's do), and how alike it and the photo look."""
    h = fit.h
    P = h.face["pos"] + fit.disp["face"]
    img = shaded(h, P, lin(fit.rgb))
    q = fit.res["pts"][:468]
    qf = (fit.s * (fit.R @ q.T)).T + fit.t
    eyed = float(np.linalg.norm(qf[33, :2] - qf[263, :2]))
    out = {"stock_err": round(float(np.linalg.norm(h.lm[:468, :2] - qf[:, :2], axis=1).mean() / eyed), 4)}
    r = landmarks.detect(img)
    if r is None:
        out["qa_err"] = None
        return out, img
    out["qa_err"] = round(float(np.linalg.norm(r["pts"][:468, :2] - qf[:, :2], axis=1).mean() / eyed), 4)
    out["identity"] = identity(fit.photo, img)
    return out, img


LIP_PAIRS = [(95, 191), (88, 80), (178, 81), (87, 82), (14, 13), (317, 312), (402, 311), (318, 310), (324, 415)]
LOWER_LIP = [95, 88, 178, 87, 14, 317, 402, 318, 324, 146, 91, 181, 84, 17, 314, 405, 321, 375]
UPPER_LIP = [191, 80, 81, 82, 13, 312, 311, 310, 415, 185, 40, 39, 37, 0, 267, 269, 270, 409]


def close_mouth(photo, res):
    """A photo with the mouth open (a smile showing teeth) with it closed: the stock heads' mouths are closed, and
    their lips can't be fitted to, or textured from, lips that are apart. Column by column (across the mouth), the
    gap between the lips is taken out: the upper lip comes down and the lower lip up, half the gap each, the face
    between the nose and the chin carried along less and less, the teeth left out. Returns (photo, res) as they were
    if the mouth is closed already."""
    pts = res["pts"]
    fw = np.linalg.norm(pts[454, :2] - pts[234, :2])
    gaps = np.array([pts[a, 1] - pts[b, 1] for a, b in LIP_PAIRS])
    if gaps.max() < fw * 0.012:
        return photo, res
    H, W = photo.shape[:2]
    mids = np.array([(pts[a, :2] + pts[b, :2]) / 2 for a, b in LIP_PAIRS])
    o = np.argsort(mids[:, 0])
    xk = np.concatenate([[pts[61, 0]], mids[o, 0], [pts[291, 0]]])
    gk = np.concatenate([[0.0], np.maximum(gaps[o], 0), [0.0]])
    yk = np.concatenate([[pts[61, 1]], mids[o, 1], [pts[291, 1]]])
    nose, chin = pts[2, 1], pts[152, 1]

    def disp(x, y):
        """Closed photo (x, y) -> how far down the open photo has that spot."""
        g = np.interp(x, xk, gk) / 2
        ym = np.interp(x, xk, yk)
        up = -g * np.clip(1 - (ym - y) / np.maximum(ym - nose, 1.0), 0, 1)
        span = np.maximum(chin - ym, 1.0)
        t = np.clip((y - ym) / span, 0, 2)
        down = g * np.where(t <= 1, 1 - 0.5 * t, 0.5 * (2 - t))
        return np.where(y < ym, up, down)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = disp(xx, yy).astype(np.float32)
    out = cv2.remap(photo, xx, yy + d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # the landmarks where the closed photo has them (the warp undone, a few rounds)
    new = pts.copy()
    yc = pts[:, 1].copy()
    for _ in range(8):
        yc = pts[:, 1] - disp(pts[:, 0], yc)
    # the inner lips (on the teeth's edge) meet at the middle
    new[:, 1] = yc
    for a, b in LIP_PAIRS:
        m = (new[a, 1] + new[b, 1]) / 2
        new[a, 1] = new[b, 1] = m
    r2 = dict(res)
    r2["pts"] = new
    r2["mouth_closed"] = round(float(gaps.max() / fw), 3)
    return out, r2


def run(slug, opts):
    """Fit one companion. Returns (index entry, report); raises RuntimeError with the reason if they can't have one."""
    people = companions()
    if slug not in people:
        raise RuntimeError("not a companion in companions.json")
    look = people[slug].get("look")
    if not look:
        raise RuntimeError("no 3D look")
    head = _heads.get(look["face"]) or _heads.setdefault(look["face"], Head(look["face"]))
    photo = photo_for(slug)
    res = landmarks.detect_photo(photo)
    if res is None:
        raise RuntimeError("no face found in the photo")
    photo, res = close_mouth(photo, res)
    fit = Fit(slug, look, head, photo, res, opts)
    rep = {"face": head.id, "mouth_closed": res.get("mouth_closed", 0)}
    yaw, pitch, roll = turn_of(fit.R)
    rep.update(yaw=round(yaw, 3), pitch=round(pitch, 3), roll=round(roll, 3), clipped=round(fit.clipped, 3))
    if max(abs(yaw), abs(pitch)) > MAX_TURN:
        raise RuntimeError(f"the photo's face is turned too far (yaw {yaw:.2f}, pitch {pitch:.2f} rad)")
    if fit.clipped > MAX_CLIPPED:
        raise RuntimeError(f"the photo's face is too far from the stock face's ({fit.clipped:.0%} of landmarks at the limit)")
    fit.shape()
    rep["fit_err"] = round(fit.fit_err, 4)
    if not np.isfinite(fit.fit_err) or fit.fit_err > MAX_FIT_ERR:
        raise RuntimeError(f"the shape fit misses the photo's landmarks by {fit.fit_err:.3f} cm")
    if max(float(np.abs(d).max()) for d in fit.disp.values()) > 32767 * STEP:
        raise RuntimeError("the shape moves a vertex further than the file can hold")
    fit.bake()
    if not (np.isfinite(fit.rgb).all() and np.isfinite(fit.alpha).all()):
        raise RuntimeError("the baked texture has invalid values")
    qa, img = quality(fit)
    rep.update(qa)
    (WORK / "previews").mkdir(parents=True, exist_ok=True)
    preview(fit, WORK / "previews" / f"{slug}.png", img)
    if qa["qa_err"] is None:
        raise RuntimeError("the landmarker finds no face on the fitted head")
    if qa["qa_err"] > MAX_QA_ERR:
        raise RuntimeError(f"the fitted head's landmarks miss the photo's by {qa['qa_err']:.3f} eye distances")
    entry = fit.write()
    rep["skin"] = entry.get("skin")
    return entry, rep


def drop(slug, index):
    """Leave a companion on the stock face: no entry, no files."""
    index.pop(slug, None)
    for ext in ("webp", "bin"):
        (OUT / f"{slug}.{ext}").unlink(missing_ok=True)


def log(line):
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with open(WORK / "fit-log.txt", "a") as fh:
        fh.write(f"{stamp} {line}\n")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--depth", type=float, default=0.3, help="how much of the photo's guessed depth to use (0..1)")
    ap.add_argument("--delight", type=float, default=1.0, help="how much of the photo's broad shading to take out")
    ap.add_argument("--no-segment", action="store_true", help="don't use the segmenter model even if it's there")
    ap.add_argument("--hair-margin", type=float, default=1.0, help="keep this many times further from the photo's hair "
                    "than usual (more: no dark streak of hair or its shadow baked at the temples)")
    ap.add_argument("--photo-beard", type=float, default=0.0, help="paint the photo's own beard (its dark hair along "
                    "and below the jaw) over the head in the beard colour, this strongly (0..1; 0, the default: off)")
    ap.add_argument("--lip-line", action="store_true", help="the lips' insides in the photo's lip colour itself (no "
                    "bright orange line between the lips)")
    ap.add_argument("--mouth-inside", action="store_true", help="the mouth's inside (the head's surfaces behind the "
                    "lips: gums, the mouth's lining) as on the stock face (no bright fragments showing when talking)")
    ap.add_argument("--clean-stubble", action="store_true", help="even out light, greyish stubble on the photo's lower "
                    "cheeks (a companion without a beard: no yellow patches there)")
    ap.add_argument("--out", help="write the files here instead of static/preview/home/live/faces3d (a trial run)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
    slugs = sorted(companions()) if a.all else a.slugs
    if not slugs:
        ap.error("name companions, or --all")
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / "index.json"
    try:
        index = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    except ValueError:
        index = {}
    opts = {"depth": a.depth, "delight": a.delight, "segment": not a.no_segment, "hair_margin": a.hair_margin,
            "photo_beard": a.photo_beard, "lip_line": a.lip_line, "mouth_inside": a.mouth_inside,
            "clean_stubble": a.clean_stubble}
    rep_path = WORK / "fit-report.json"
    try:
        report = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    except ValueError:
        report = {}
    if not (Path(landmarks.MODELS) / "selfie_multiclass_256x256.tflite").exists() and opts["segment"]:
        log("note: no selfie_multiclass_256x256.tflite in the models folder; the face is found by colour instead")
    ok, failed = [], []
    for s in slugs:
        try:
            entry, rep = run(s, opts)
            index[s] = entry
            report[s] = dict(rep, status="ok")
            ok.append(s)
            log(f"ok {s} {entry['face']} fit {rep['fit_err']:.3f} cm, landmarks {rep['qa_err']:.3f} (stock {rep['stock_err']:.3f}), "
                f"identity {rep.get('identity')}, turn {rep['yaw']:+.2f}/{rep['pitch']:+.2f}")
        except Exception as e:  # one companion failing must not stop the rest: they keep the stock face
            drop(s, index)
            report[s] = {"status": "failed", "reason": f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)}
            failed.append(s)
            log(f"FAILED {s}: {report[s]['reason']} (stays on the stock face)")
        # saved after each one, so an interrupted run keeps what it did
        tmp = OUT / ".index.json.tmp"
        tmp.write_text(json.dumps(dict(sorted(index.items())), indent=1) + "\n")
        os.replace(tmp, idx_path)
        rep_path.write_text(json.dumps(dict(sorted(report.items())), indent=1) + "\n")
    log(f"done: {len(ok)} ok, {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else "") + f"; report {rep_path}")
    return 0 if ok or not failed else 1


if __name__ == "__main__":
    sys.exit(main())
