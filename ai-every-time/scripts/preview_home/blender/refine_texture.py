"""Paint Mojeed's high-top fade into their photo face texture (live/faces3d/<slug>.webp), using where each texel lies
on the head (bake_maps.py, baked in Blender) and the high-top's cut line (build_hightop.py's parameters, in
<slug>.json next to this file).

    python scripts/preview_home/blender/refine_texture.py mojeed-abisiga <headdir> [--in tex.webp] [--out tex.webp]

- Under the high-top the scalp is the darkest the page's skin recolour gives (it only shows at the hair's edge).
- Below the hair's cut edge, at the sides and back, the hair fades to skin: dense at the cut, thinning with a fine
  grain to bare skin over `len_side` / `len_back`; at the forehead the line is crisp (a line-up). In front of the
  ears the sideburns carry a thinner stubble down to the beard.
- The stock head's painted scalp band (baked dark by fit.py) and the photo's own hair at the temples are skin again
  below the fade, filled smoothly from the skin round them, so the sides of the head and the ears show. The ears
  take the stock head's own ear again (in the photo's tone) where the beard or the band was painted over them.
Everything is smooth in 3D (no texture-space boxes), so UV seams don't show. The texture stays in the stock head's
colours: the page's skin recolour keeps only each texel's lightness relative to the stock skin, so the fade is
painted as lightness (skin times a factor; the page applies a factor k as k^0.85, and no darker than 0.12).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "static/preview/home/live"
HERE = Path(__file__).resolve().parent
LUM = np.array([0.2126, 0.7152, 0.0722])
sys.path.insert(0, str(ROOT / "scripts/preview_home/photo_faces"))
import glb  # noqa: E402
sys.path.insert(0, str(HERE))
import hightop_cut  # noqa: E402


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def ss(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def fill(val, w, rest, sigmas=(2, 4, 8, 16, 32, 64, 128)):
    """Values where w > 0 spread smoothly into the rest (normalised Gaussian filtering, fine to coarse)."""
    out = np.zeros_like(val); got = np.zeros(val.shape[:2])
    for s in sigmas:
        num = gaussian_filter(val * w[..., None], (s, s, 0)); den = gaussian_filter(w, s)
        est = num / np.maximum(den, 1e-6)[..., None]
        take = (den > 1e-3) & (got < 0.5)
        out[take] = est[take]; got[take] = 1
    out[got < 0.5] = rest
    return out


def lb_f(c):
    return c @ LUM


def dst_dbg(a):
    return Path(a.out or "refine_texture")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slug"); ap.add_argument("headdir")
    ap.add_argument("--in", dest="inp"); ap.add_argument("--out")
    a = ap.parse_args()
    cfg = json.loads((HERE / f"{a.slug}.json").read_text())
    H = dict(zf=0.104, zb=-0.100, cut_pow=2); H.update(cfg["hightop"])
    F = cfg["fade"]
    src = Path(a.inp) if a.inp else LIVE / "faces3d" / f"{a.slug}.webp"
    img = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64) / 255
    rgb, alpha = lin(img[..., :3]), img[..., 3].copy()
    look = json.loads((LIVE / "companions.json").read_text())["people"][a.slug]["look"]
    g = glb.read(LIVE / "people" / f"{look['photo']['face']}-head.glb")
    st = lin(np.asarray(g["images"][g["meshes"]["face"]["image"]].convert("RGB")).astype(np.float64) / 255)
    pos = np.load(Path(a.headdir) / "pos.npy").astype(np.float64)
    ok = np.isfinite(pos[..., 0])
    P = np.nan_to_num(pos)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    ax = np.abs(x)
    zc = (H["zf"] + H["zb"]) / 2
    s = np.sin(np.arctan2(z - zc, x))                       # +1 front, -1 back (as build_hightop's rings)
    ycut = hightop_cut.ycut(x, z, H)                         # the hair's cut edge, exactly as build_hightop.py's
    wf = hightop_cut.front_weight(x, z, H) if H.get("corner") else np.maximum(0, s) ** F["front_pow"]
    if F.get("fade_corner"):   # the fade's own (wider, further back) corner: the temples stay light under the corners
        wf = hightop_cut.front_weight(x, z, dict(H, corner=F["fade_corner"]))
    L = F["len_side"] + (F["len_front"] - F["len_side"]) * wf \
        + (F["len_back"] - F["len_side"]) * np.maximum(0, -s) ** 2
    d = ycut - y                                              # > 0 below the cut
    lum = rgb @ LUM
    fh = ok & (y > 1.715) & (y < 1.742) & (z > 0.085) & (ax < 0.04) & (alpha > 0.9)
    S = np.median(rgb[fh], 0); sl = S @ LUM

    # where this may paint: the scalp, the sides and back of the head and the neck behind the jaw, not the face
    face = ss(0.035, 0.06, z) * (1 - ss(0.042, 0.056, ax)) * (1 - ss(1.728, 1.742, y))     # the face's front
    jaw = (1 - ss(1.675, 1.695, y)) * ss(-0.02, 0.01, z)                                     # beard and jaw
    # ... but in front of the ears, above the jaw, the photo's beard paint is taken away (the sideburns are thin)
    jaw = jaw * (1 - ss(0.058, 0.066, ax) * ss(1.652, 1.664, y) * (1 - ss(0.045, 0.06, z)))
    W = ok * (1 - np.maximum(face, jaw))
    # the ears: the stock head's texture is skin there (its scalp round them is painted hair)
    ear = ok * ss(0.070, 0.076, ax) * (1 - ss(1.745, 1.752, y)) * ss(1.63, 1.64, y) * ss(-0.05, -0.04, z) \
        * (1 - ss(0.04, 0.05, z)) * ss(0.4, 0.6, gaussian_filter(st @ LUM, 1.5) / (np.median(st[fh], 0) @ LUM))

    # 1. skin again where the old band (or the photo's hair) is painted dark: filled from the skin round it
    dark_old = ok & (lum < F["restore_below"] * sl)
    good = ok & (lum > 0.75 * sl) & (lum < 1.5 * sl) & (alpha > 0.5)
    skin = fill(rgb, good.astype(float), S)
    skin = skin * np.clip(sl / np.maximum(skin @ LUM, 1e-6), 0.85, 1.2)[..., None]      # in the face's tone
    rw = gaussian_filter((dark_old & (W > 0.01)).astype(float), 1.5) * W
    base = rgb * (1 - rw[..., None]) + skin * rw[..., None]
    # the ears: the stock ear, in the photo's tone, where they were painted over
    sm = np.median(st[ear > 0.5], 0)
    ew = ear * gaussian_filter(dark_old.astype(float), 1.5)
    base = base * (1 - ew[..., None]) + (st * (S / np.maximum(sm, 1e-4)))[..., :] * ew[..., None]

    # the photo is turned a little (to the companion's left): its far temple and cheek's side, near its outline, is
    # baked from a sliver of the photo and leaves a dark seam there. That band is taken from the near side, mirrored.
    if F.get("mirror_band"):
        from scipy.spatial import cKDTree
        mb = F["mirror_band"]
        wm = ok * ss(mb["x"][0], mb["x"][1], x * mb["side"]) * ss(mb["y"][0], mb["y"][1], y) \
            * (1 - ss(mb["y"][2], mb["y"][3], y)) * (1 - ss(mb["z"][0], mb["z"][1], z))
        src_t = ok & (x * mb["side"] < -0.02)
        tree = cKDTree(P[src_t])
        sel = wm > 0.001
        q = P[sel] * np.array([-1, 1, 1])
        _, j = tree.query(q)
        mir = base.copy()
        mir[sel] = base[src_t][j]
        base = base * (1 - wm[..., None]) + mir * wm[..., None]
        print("mirrored", int((wm > 0.5).sum()))

    # the photo's edge on the forehead and temples: fit.py's photo patch ends there, and where the old dark band and
    # the photo's own hair at the temples used to hide it, its edge now shows as thin dark arcs and steps in tone. On
    # the temples and the top of the forehead, thin dark lines (darker than the skin round them) are filled from the
    # skin round them, and the tone is evened out at the scale of those steps (the larger shading is kept).
    if F.get("seam"):
        from scipy.ndimage import label, median_filter
        sm_ = F["seam"]
        lab_, _ = label(ok)
        skin_i = lab_ == np.bincount(lab_[ok]).argmax()          # the head's own skin (not the eyes or the mouth)
        temple = ss(sm_["x"][0], sm_["x"][1], ax) * (1 - ss(sm_["x"][2], sm_["x"][3], ax))
        where = skin_i * ss(sm_["y"][0], sm_["y"][1], y) * np.maximum(temple, ss(sm_["y"][2], sm_["y"][3], y))
        where = gaussian_filter(where, 4) * skin_i
        lb = base @ LUM
        med = median_filter(np.where(skin_i, lb, np.nan_to_num(lb)), size=sm_["line"])
        r_ = lb / np.maximum(med, 1e-6)
        bright = 2 - sm_["dark"]                                   # (and thin light lines, as much lighter)
        line = gaussian_filter(np.maximum(1 - ss(sm_["dark"] - 0.08, sm_["dark"], r_), ss(bright, bright + 0.08, r_)), 1.0) * where
        keep = (skin_i & (r_ > sm_["dark"]) & (r_ < bright)).astype(float)
        def wavg(v, sg):
            return gaussian_filter(v * keep[..., None], (sg, sg, 0)) / np.maximum(gaussian_filter(keep, sg), 1e-6)[..., None]
        fill_ = wavg(base, 3)
        base = base * (1 - line[..., None]) + fill_ * line[..., None]
        # tone: the variation between sigma lo and hi taken out (steps along the patch's edge), finer grain kept
        lo, hi = sm_["sigma"]
        L_lo = wavg(base, lo) @ LUM; L_hi = wavg(base, hi) @ LUM
        g = np.clip(L_hi / np.maximum(L_lo, 1e-6), 0.6, 1.6) ** sm_.get("even", 1.0)
        base = base * (1 + (g - 1) * where)[..., None]
        # the patch's edge itself (where fit.py's alpha steps), down the sides of the face too: there the tone at larger
        # scales is replaced by its wide average, so the step becomes a gentle ramp
        from scipy.ndimage import sobel, distance_transform_edt
        ga = gaussian_filter(alpha, 1.5)
        edge = np.hypot(sobel(ga, 0), sobel(ga, 1)) > 0.08
        de = distance_transform_edt(~edge)
        side = ss(sm_["edge_y"][0], sm_["edge_y"][1], y) * np.maximum(ss(0.035, 0.045, ax), ss(1.715, 1.725, y))
        we = (1 - ss(sm_["edge_r"][0], sm_["edge_r"][1], de)) * skin_i * side * (1 - ear)
        we = gaussian_filter(we, 3) * skin_i
        sg = sm_["edge_sigma"]
        L_w = wavg(base, sg) @ LUM; L_f = wavg(base, 2) @ LUM
        C_w = wavg(base, sg); C_w = C_w / np.maximum(C_w @ LUM, 1e-6)[..., None]   # the wide average's hue too
        evened = C_w * (L_w * np.clip(lb_f(base) / np.maximum(L_f, 1e-6), 0.7, 1.4))[..., None]
        base = base * (1 - we[..., None]) + evened * we[..., None]
        if F.get("debug"):
            Image.fromarray((np.clip(np.dstack([line, where, we]), 0, 1) * 255).astype(np.uint8)).save(str(dst_dbg(a)) + ".seam.png")
        print("seam lines", int((line > 0.5).sum()))

    # the middle of the forehead under the hairline: the head's UV seam runs down it, and fit.py left a faint dark
    # wedge along it (hidden under the hair until the hairline was raised). It is filled from the forehead either side.
    if F.get("forehead_fill"):
        ff = F["forehead_fill"]
        wf_ = ok * (1 - ss(ff["x"][0], ff["x"][1], ax)) * ss(ff["y"][0], ff["y"][1], y) * ss(0.03, 0.05, z)
        src_f = (ok & (wf_ < 0.01) & (ax < 0.04) & (y > ff["y"][0] - 0.01) & (z > 0.04)).astype(float)
        base = base * (1 - wf_[..., None]) + fill(base, src_f, S, sigmas=(3, 6, 12, 24, 48)) * wf_[..., None]

    # the photo's highlights (its light is warmer and from higher than the page's, which lights the face flatter): a
    # soft lift of the skin's lightness on the forehead and the cheekbones, mirrored
    for hl in F.get("highlights", []):
        for sx in ([1, -1] if hl["at"][0] != 0 else [1]):
            c_ = np.array(hl["at"]) * [sx, 1, 1]
            dd = np.linalg.norm((P - c_) / np.array(hl.get("scale", [1, 1, 1])), axis=-1) / hl["r"]
            base = base * (1 + (hl["k"] - 1) * np.clip(1 - dd ** 2, 0, 1) ** 2 * ok)[..., None]

    # 2. the fade: hair density 1 at and above the cut, thinning to 0 at L below it, with a fine grain
    rng = np.random.default_rng(5)
    gr = rng.random(lum.shape)
    gr = np.clip(0.5 + (0.65 * (gr - 0.5) + 0.35 * (gaussian_filter(gr, 1.0) - 0.5) * 3), 0, 1)
    t = np.clip(d / np.maximum(L, 1e-4), 0, 1)
    # (dense close-cropped hair for the first `plateau` of the length, then thinning out)
    pl = F.get("plateau", 0.0)
    t = np.clip((t - pl) / (1 - pl), 0, 1)
    dens = np.where(d <= 0, 1.0, (1 - t) ** F["gamma"])
    dens = np.where(d <= 0, 1.0, np.clip(dens * (1 + F["grain"] * (2 * gr - 1)), 0, 1))
    # the sideburns: in front of the ears, from the fade down to the beard
    sbw = ss(0.060, 0.074, ax) * ss(-0.025, -0.005, z) * (1 - ss(0.03, 0.055, z)) * ss(1.63, 1.66, y) * (1 - ear)
    dens = np.maximum(dens, F["sideburn"] * sbw * (1 + F["grain"] * (2 * gr - 1)))
    dens = dens * (1 - ear * (d > 0))                          # no stubble on the ears themselves
    zone = W * ss(-0.002, 0.0, L + 0.004 - d)                  # where the fade (or the hair above it) is painted
    zone = np.maximum(zone, sbw * W)
    fade_d = np.clip(dens, 0, 1) * zone * (1 - sbw)               # (for the hair paint below)
    f = (1 - np.clip(dens, 0, 1) * (1 - F["dark"])) ** (1 / 0.85)
    faded = base * f[..., None]
    out = base * (1 - zone[..., None]) + faded * zone[..., None]
    # the beard, as the photo's: a thin chinstrap from the sideburns along the jaw's edge (a band `band` wide hugging
    # it, `band_up` of it on the face), joining a fuller goatee on the chin and under it, and a thin moustache with a
    # gap at the middle; the lower cheeks and the skin between the moustache and the jaw band are clear. It is drawn
    # in a chart of the lower face: theta, the angle round the face from the front (degrees, atan2(|x|, z)), times
    # `r` metres, against the height y. `jaw` is the jaw's edge in that chart (theta, y), from the chin up the back
    # of the jaw to the sideburn. Whatever fit.py or the photo left dark in the lower face outside it (the photo's
    # beard there, fit.py's painted beard) is skin again, filled from the skin round it; the beard is painted as
    # lightness over that.
    if F.get("beard"):
        from scipy.ndimage import label
        bd = F["beard"]
        lab3, _ = label(ok)
        isl = lab3 == np.bincount(lab3[ok]).argmax()            # the head's own skin piece
        th = np.degrees(np.arctan2(ax, z - bd.get("z0", 0.0)))
        rr_ = bd.get("r", 0.08) * np.pi / 180
        U, V = th * rr_, y
        # the chinstrap: within band / 2 (3D) of its centre line, given in the chart (theta, y) from the chin along the
        # jaw, round its corner and up in front of the ear to the sideburn's top, laid on the head (each point onto the
        # nearest texel of the lower face in the chart)
        from scipy.spatial import cKDTree
        jw = np.array(bd["strap"], float)
        dense = []
        for k in range(len(jw) - 1):
            seg = np.hypot((jw[k + 1, 0] - jw[k, 0]) * rr_, jw[k + 1, 1] - jw[k, 1])
            for f_ in np.linspace(0, 1, max(2, int(seg / 0.0005)), endpoint=False):
                dense.append(jw[k] + (jw[k + 1] - jw[k]) * f_)
        dense.append(jw[-1]); dense = np.array(dense)
        lf = isl & (z > -0.03) & (y < 1.76) & (y > 1.5)
        ct = cKDTree(np.c_[U[lf], V[lf]])
        _, jx = ct.query(np.c_[dense[:, 0] * rr_, dense[:, 1]])
        c3 = P[lf][jx]
        d3, _ = cKDTree(c3).query(P.reshape(-1, 3))
        d3 = d3.reshape(U.shape)
        e = bd["edge"]
        strap = 1 - ss(bd["band"] / 2, bd["band"] / 2 + e, d3)
        if bd.get("strap_dens"):   # (thinner up the sideburn, into the fade)
            strap = strap * np.interp(V, bd["strap_dens"]["y"], bd["strap_dens"]["k"])
        # the goatee: under the lower lip to the chin and under it, narrowing to a point at the bottom
        g = bd["goatee"]
        gw = np.interp(V, g["y"], g["x"], left=g["x"][0], right=0.0)       # its half width (|x|, m) by height
        goat = (1 - ss(gw - g["soft"], gw, ax)) * (1 - ss(g["top"] - e * 0.6, g["top"], V)) * ss(g["bottom"] - g["neck"], g["bottom"], V)
        # under the jaw, the beard thins out down the neck (the chinstrap's underside as the goatee's)
        nb = np.interp(th, bd["neck"]["theta"], bd["neck"]["y"])
        lower = ss(nb - bd["neck"]["soft"], nb, V)
        core = np.maximum(strap, goat) * lower
        mo = bd["moustache"]
        mous = ss(mo["y"][0], mo["y"][1], y) * (1 - ss(mo["y"][2], mo["y"][3], y)) * (1 - ss(mo["x"][0], mo["x"][1], ax)) \
            * ss(mo["gap"][0], mo["gap"][1], ax) * ss(mo["z"][0], mo["z"][1], z) * mo["dens"]
        mous = gaussian_filter(mous, mo.get("blur", 0.0)) if mo.get("blur") else mous
        bw = np.maximum(core * bd["dens"], mous) * isl
        gk = np.where(mous > core * bd["dens"], mo.get("grain", bd["grain"]), bd["grain"])   # (finer in the moustache)
        # the beard's edge wavers a little (hairs, not a stencil)
        wob = gaussian_filter(rng.random(lum.shape), 1.5)
        bw = np.clip(bw * (1 + bd.get("wobble", 0.0) * (wob - 0.5) * 4), 0, 1)
        if bd.get("mottle"):   # thicker and thinner patches (a real beard's density varies), not one even fill
            mt = gaussian_filter(rng.random(lum.shape), bd.get("mottle_sigma", 6.0))
            mt = (mt - mt.mean()) / (mt.std() + 1e-9)
            bw = np.clip(bw * (1 - bd["mottle"] * np.clip(0.5 - 0.5 * mt, 0, 1)), 0, 1)
        # clear skin where the beard isn't: the lower face, below the nose, not the lips or the nostrils
        lips = ss(-0.002, 0.002, 0.032 - ax) * ss(1.594, 1.598, y) * (1 - ss(1.624, 1.628, y)) * ss(0.10, 0.11, z)
        nose = (1 - ss(0.016, 0.022, ax)) * ss(1.636, 1.641, y) * ss(0.12, 0.13, z)
        lowface = isl * (1 - ss(bd["clear_to"] - 0.006, bd["clear_to"], y)) * (1 - lips) * (1 - nose)
        darkb = lowface * (1 - ss(0.55, 0.85, (out @ LUM) / np.maximum(skin @ LUM, 1e-6)))
        clr = gaussian_filter(darkb, 1.5) * (1 - bw)
        out = out * (1 - clr[..., None]) + skin * clr[..., None]
        gr2 = rng.random(lum.shape)
        gr2 = np.clip(0.5 + 0.6 * (gr2 - 0.5) + 0.4 * (gaussian_filter(gr2, 1.2) - 0.5) * 3, 0, 1)
        bdens = np.clip(bw * (1 + gk * (2 * gr2 - 1)), 0, 1)
        fb = (1 - bdens * (1 - F["dark"])) ** (1 / 0.85)
        out = out * (1 - bw * (1 - fb))[..., None]
        zone = np.maximum(zone, np.maximum(bw, clr))
        if F.get("debug"):
            Image.fromarray((np.clip(np.dstack([bw, clr, strap]), 0, 1) * 255).astype(np.uint8)).save(str(dst_dbg(a)) + ".beard.png")
        print("beard", int((bw > 0.5).sum()), "cleared", int((clr > 0.5).sum()))
    # the gutter round each piece of the head: the nearest painted texel's colour (else filtering at the seams, such as
    # the one down the middle of the forehead, pulls in fit.py's old colours there as a thin dark line)
    from scipy.ndimage import distance_transform_edt as _edt
    dg_, (gi, gj) = _edt(~ok, return_indices=True)
    gut = (~ok) & (dg_ <= F.get("gutter", 4))   # only the gutter (other meshes' pieces of the texture stay as they are)
    # ... and all of each narrow notch into the head's piece (such as the V where the seam down the middle of the
    # forehead opens into the scalp): filtering pulls their middle in too, a dark line down the forehead otherwise
    if F.get("notch"):
        from scipy.ndimage import binary_closing
        k_ = F["notch"]; yy_, xx_ = np.mgrid[-k_:k_ + 1, -k_:k_ + 1]
        gut = gut | (binary_closing(ok, structure=(xx_ ** 2 + yy_ ** 2) <= k_ * k_) & ~ok)
    out = np.where(ok[..., None], out, np.where(gut[..., None], out[gi, gj], rgb))
    # the whites of the eyes: the stock eyeball's are far brighter against dark skin than the photo's (which the lids
    # shade): dimmed round the pupil (found as the darkest spot near "near", texture pixels row, column)
    if F.get("sclera"):
        e = F["sclera"]; r0, c0 = e["near"]
        win = lum[r0 - 30:r0 + 30, c0 - 30:c0 + 30]
        iy, ix = np.unravel_index(np.argmin(gaussian_filter(win, 2)), win.shape)
        cy, cx = r0 - 30 + iy, c0 - 30 + ix
        yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]]
        rr = np.hypot(yy - cy, xx - cx)
        a_, b_, c_, d_ = e["r"]
        ws = ss(a_, b_, rr) * (1 - ss(c_, d_, rr))
        out = out * (1 - ws[..., None] * (1 - np.array(e["k"])[None, None]))
        print("pupil at", cy, cx)
    alpha = np.where(ok & (np.maximum(rw, zone) > 0.02), np.maximum(alpha, np.maximum(rw, zone)), alpha)
    # all of the head's skin above `all_photo_above` is this texture's own (photo, fill, fade, beard): there the page
    # paints none of the stock face's scalp hair, brows, lids or beard. Partly (alpha between 0 and 1, as fit.py leaves
    # round the photo's patch) they showed as dark arcs on the temples and down the sides of the face.
    if F.get("all_photo_above"):
        from scipy.ndimage import label
        lab2, _ = label(ok)
        skin2 = lab2 == np.bincount(lab2[ok]).argmax()
        y0_, y1_ = F["all_photo_above"]
        alpha = np.maximum(alpha, skin2 * ss(y0_, y1_, y))   # (not blurred: that dipped along the seams)
    # the fade's densest part: the page's skin recolour can't go darker than 0.12 of the skin, a dark brown that read
    # as a grey band under the hair. There the stock head's scalp-hair paint (the companion's hair colour, near black)
    # is let through, by as much as the hair is dense, so the fade darkens up into the hair as in the photo.
    if F.get("hair_paint"):
        hp_ = F["hair_paint"]
        alpha = np.minimum(alpha, 1 - hp_ * ss(hp_ * 0 + 0.35, 1.0, gaussian_filter(fade_d, 0.7)))
    alpha = np.where(gut, alpha[gi, gj], alpha)   # (the alpha too: else the stock paint shows along the seams)
    dst = Path(a.out) if a.out else src
    rgba = np.dstack([srgb(out), alpha])
    Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(dst, "WEBP", quality=80, method=6, exact=True)
    print(dst, "skin", (srgb(S) * 255).round(), "restored", int((rw > 0.5).sum()), "fade", int((zone > 0.5).sum()),
          "ears", int((ew > 0.5).sum()))


if __name__ == "__main__":
    main()
