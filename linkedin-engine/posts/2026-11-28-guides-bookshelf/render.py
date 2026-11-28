"""Photo-style bookshelf: cloth-bound spines rendered with numpy + PIL.

Matches the reference layout: spines fill the frame, hairline seams, light from the left,
titles set high on the spine and reading top to bottom, a small mark two-thirds down.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 2160, 2700
SS = 2  # ink supersampling
FONT = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
rng = np.random.default_rng(11)

CREAM_INK = (240, 229, 210)
DARK_INK = (38, 32, 28)
RED_INK = (150, 44, 33)

# title, cloth colour, ink, mark, light slope (+ darker to the right, - darker to the left), relative width
BOOKS = [
    dict(title=["Claude,", "from", "the first", "click"], cloth=(204, 84, 38), ink=CREAM_INK, mark="burst", slope=0.36, w=58),
    dict(title="Brief Claude like a colleague", start=0.12, cloth=(231, 216, 196), ink=DARK_INK, mark="rule", mark_ink=(200, 85, 44), slope=0.12, w=50),
    dict(title="Skill, project or connector?", start=0.115, cloth=(65, 83, 98), ink=CREAM_INK, mark="network", slope=0.06, w=44),
    dict(title="Claude skills, from zero", start=0.125, size=0.64, cloth=(102, 98, 70), ink=CREAM_INK, mark=None, slope=0.26, w=38),
    dict(title="Better slides, less effort", start=0.09, cloth=(217, 140, 51), ink=DARK_INK, mark="dot", mark_ink=(244, 232, 212), slope=0.38, w=55),
    dict(title="Cowork, from zero", start=0.12, size=0.62, cloth=(167, 63, 51), ink=CREAM_INK, mark="rule", mark_ink=(236, 214, 200), band=(240, 222, 205), slope=0.30, w=38),
    dict(title="Set up Cowork once", start=0.17, size=0.64, cloth=(131, 139, 103), ink=DARK_INK, mark="square", mark_ink=(30, 30, 28), slope=0.18, w=40),
    dict(title="Give every job a home", start=0.115, cloth=(64, 50, 41), ink=CREAM_INK, mark="chain", slope=0.42, w=42),
    dict(title="Ask Claude about your data", start=0.12, cloth=(52, 80, 80), ink=CREAM_INK, mark="bars", slope=0.30, w=43),
    dict(title="Infographics that stay sharp", start=0.13, cloth=(189, 81, 46), ink=DARK_INK, mark=None, slope=0.08, w=46),
    dict(title="Stop running out of Claude", start=0.11, size=0.66, cloth=(214, 200, 183), ink=RED_INK, mark="warning", slope=-0.14, w=47),
]


def smooth_noise(h, w, gh, gw):
    g = rng.standard_normal((max(gh, 2), max(gw, 2))).astype(np.float32)
    a = np.asarray(Image.fromarray(g, mode="F").resize((w, h), Image.BICUBIC))
    return (a - a.mean()) / (a.std() + 1e-6)


def blur1d(v, sigma):
    r = int(sigma * 3) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(v, r, mode="reflect"), k / k.sum(), mode="valid")


def box(a, r, axis):
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="reflect"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def norm(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def cloth_texture(h, w):
    """Book cloth: short crossing fibres, a faint weave rhythm and uneven yarns (no grid)."""
    warp = norm(box(box(box(rng.standard_normal((h, w)).astype(np.float32), 5, 0), 5, 0), 1, 1))
    weft = norm(box(box(box(rng.standard_normal((h, w)).astype(np.float32), 4, 1), 4, 1), 1, 0))
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    wob = blur1d(rng.standard_normal(h), 10)[:, None] * 1.2
    weave = np.sin(2 * np.pi * (x + wob) / 3.7) * np.sin(2 * np.pi * y / 3.5)
    rows = blur1d(rng.standard_normal(h), 1.2)[:, None]
    cols = blur1d(rng.standard_normal(w), 1.2)[None, :]
    fine = rng.standard_normal((h, w)).astype(np.float32)
    t = 0.55 * warp + 0.55 * weft + 0.22 * weave + 0.12 * norm(rows) + 0.12 * norm(cols) + 0.28 * fine
    return norm(t)


def rounded_mask(h, w, r_top, r_bot):
    """Anti-aliased spine silhouette with slightly uneven long edges."""
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    jl = blur1d(rng.standard_normal(h), 6)[:, None] * 0.9
    jr = blur1d(rng.standard_normal(h), 6)[:, None] * 0.9
    d = np.minimum(x + 0.5 - jl, w - 0.5 - x - jr)
    d = np.minimum(d, np.minimum(y + 0.5, h - 0.5 - y))
    for r, cy in ((r_top, r_top), (r_bot, h - r_bot)):
        for cx in (r, w - r):
            inside = ((y < cy) if cy == r_top else (y > cy)) & ((x < cx) if cx == r else (x > cx))
            dist = r - np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            d = np.where(inside, np.minimum(d, dist), d)
    return np.clip(d, 0, 1)


def draw_mark(d, kind, cx, cy, s, ink):
    """s = spine width in supersampled px."""
    if kind == "burst":
        R, r = 0.29 * s, 0.075 * s
        for i in range(16):
            a = np.pi * 2 * i / 16
            d.line([(cx + r * np.cos(a), cy + r * np.sin(a)), (cx + R * np.cos(a), cy + R * np.sin(a))], fill=ink, width=max(2, int(0.03 * s)))
    elif kind == "rule":
        L = 0.24 * s
        d.rectangle([cx - L, cy - 0.011 * s, cx + L, cy + 0.011 * s], fill=ink)
    elif kind == "network":
        rr, lw = 0.1 * s, max(2, int(0.036 * s))
        pts = [(cx, cy - 0.19 * s), (cx - 0.21 * s, cy + 0.15 * s), (cx + 0.21 * s, cy + 0.15 * s)]
        for (ax, ay), (bx, by) in ((pts[0], pts[1]), (pts[0], pts[2]), (pts[1], pts[2])):
            vx, vy = bx - ax, by - ay
            n = np.hypot(vx, vy)
            d.line([(ax + vx / n * rr, ay + vy / n * rr), (bx - vx / n * rr, by - vy / n * rr)], fill=ink, width=lw)
        for px_, py_ in pts:
            d.ellipse([px_ - rr, py_ - rr, px_ + rr, py_ + rr], outline=ink, width=lw)
    elif kind == "dot":
        r = 0.09 * s
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ink)
    elif kind == "square":
        r = 0.17 * s
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=ink)
    elif kind == "chain":
        rw, rh, lw, step = 0.085 * s, 0.1 * s, max(2, int(0.04 * s)), 0.33 * s
        n = 5
        top = cy - step * (n - 1) / 2
        for i in range(n):
            yy = top + i * step
            d.ellipse([cx - rw, yy - rh, cx + rw, yy + rh], outline=ink, width=lw)
            if i < n - 1:
                d.line([(cx, yy + rh), (cx, yy + step - rh)], fill=ink, width=lw)
    elif kind == "bars":
        bw, gap = 0.1 * s, 0.06 * s
        hs = [0.18 * s, 0.3 * s, 0.42 * s]
        left = cx - (3 * bw + 2 * gap) / 2
        base = cy + 0.17 * s
        for i, hh in enumerate(hs):
            x0 = left + i * (bw + gap)
            d.rectangle([x0, base - hh, x0 + bw, base], fill=ink)
    elif kind == "warning":
        a = 0.36 * s
        lw = max(3, int(0.05 * s))
        tri = [(cx, cy - a * 0.95), (cx + a, cy + a * 0.75), (cx - a, cy + a * 0.75)]
        d.line(tri + [tri[0], tri[1]], fill=ink, width=lw, joint="curve")
        d.rounded_rectangle([cx - lw * 0.55, cy - a * 0.38, cx + lw * 0.55, cy + a * 0.28], radius=lw * 0.5, fill=ink)
        d.ellipse([cx - lw * 0.7, cy + a * 0.42, cx + lw * 0.7, cy + a * 0.42 + lw * 1.4], fill=ink)


def ink_layer(book, w, h):
    """Title and mark as an alpha mask (supersampled, then reduced)."""
    sw, sh = w * SS, h * SS
    layer = Image.new("L", (sw, sh), 0)
    mark_layer = Image.new("L", (sw, sh), 0)
    title = book["title"]
    if isinstance(title, list):  # stacked horizontal lines, like a label; letters narrowed a touch
        squeeze = 0.86
        tw = int(sw / squeeze)
        tmp = Image.new("L", (tw, sh), 0)
        fs = int(0.45 * tw)
        font = ImageFont.truetype(FONT, fs)
        while max(font.getlength(t) for t in title) > 0.9 * tw:
            fs -= 2
            font = ImageFont.truetype(FONT, fs)
        d = ImageDraw.Draw(tmp)
        y = 0.215 * sh
        for t in title:
            d.text((tw / 2, y), t, font=font, fill=255, anchor="ms", stroke_width=max(1, fs // 110), stroke_fill=255)
            y += fs * 1.1
        layer.paste(tmp.resize((sw, sh), Image.LANCZOS), (0, 0))
        text_end = y / sh
    else:
        fs = int(book.get("size", 0.6) * sw)
        font = ImageFont.truetype(FONT, fs)
        start = book.get("start", 0.115)
        while font.getlength(title) > (0.555 - start) * sh:
            fs -= 2
            font = ImageFont.truetype(FONT, fs)
        cap = font.getbbox("H", anchor="ls")[1] * -1
        length = font.getlength(title)
        pad = int(fs * 0.4)
        tmp = Image.new("L", (int(length) + 2 * pad, int(fs * 1.6) + 2 * pad), 0)
        base = pad + int(fs * 1.15)
        ImageDraw.Draw(tmp).text((pad, base), title, font=font, fill=255, anchor="ls", stroke_width=max(1, fs // 110), stroke_fill=255)
        rot = tmp.rotate(-90, expand=True)  # reads top to bottom
        # in the rotated image, original row r maps to column (tmp_h - 1 - r)
        centre_col = tmp.size[1] - 1 - (base - cap / 2)
        ox = int(round(sw / 2 - centre_col))
        oy = int(round(start * sh - pad))
        layer.paste(rot, (ox, oy), rot)
        text_end = start + length / sh
    if book.get("mark"):
        kind = book["mark"]
        pos = {"burst": 0.61, "rule": 0.665, "network": 0.70, "dot": 0.655, "square": 0.86, "chain": 0.665, "bars": 0.70, "warning": 0.69}[kind]
        pos = max(pos, text_end + 0.06)
        draw_mark(ImageDraw.Draw(mark_layer), kind, sw / 2, pos * sh, sw, 255)
    small = lambda im: np.asarray(im.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0
    return small(layer), small(mark_layer)


def shade_profile(w, h, slope):
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    if slope >= 0:
        g = 1 - slope * np.clip((u - 0.15) / 0.85, 0, 1) ** 1.35
    else:
        g = 1 + slope * np.clip((0.85 - u) / 0.85, 0, 1) ** 1.35
    px = np.arange(w, dtype=np.float32)
    g *= 1 - 0.22 * np.exp(-px / 5.0) - 0.30 * np.exp(-(w - 1 - px) / 7.0)  # rolled edges
    g *= 1 + 0.035 * np.exp(-((u - 0.28) / 0.16) ** 2)  # soft sheen
    yy = np.arange(h, dtype=np.float32)
    v = 1 + 0.035 * np.exp(-yy / 4.0) - 0.03 * np.exp(-((yy - 16) / 8.0) ** 2)  # head cap
    v *= 1 - 0.06 * np.exp(-(h - 1 - yy) / 10.0)
    v *= 1.015 - 0.03 * yy / h
    return g[None, :] * v[:, None]


def render_book(book, w, h):
    tex = cloth_texture(h, w)
    cloth = np.empty((h, w, 3), np.float32)
    base = np.array(book["cloth"], np.float32)
    cloth[:] = base * 0.92 + np.array([150, 140, 126], np.float32) * 0.08 * (base.mean() / 140)
    band_top = None
    if book.get("band"):
        band_top = int(0.885 * h)
        cloth[band_top:] = np.array(book["band"], np.float32)
    lum = np.mean(cloth, axis=2, keepdims=True)
    amp = np.where(lum > 170, 0.028, 0.05)
    mott = smooth_noise(h, w, h // 90, max(2, w // 90))
    streak = smooth_noise(h, w, h // 260, max(2, w // 3))
    hue = np.stack([smooth_noise(h, w, h // 200, 2) for _ in range(3)], axis=2)
    cloth *= (1 + amp * tex[..., None]) * (1 + 0.022 * mott[..., None] + 0.014 * streak[..., None]) * (1 + 0.008 * hue)
    # a little wear: lighter, fuzzy fraying along the edges and the head
    px = np.arange(w, dtype=np.float32)[None, :]
    py = np.arange(h, dtype=np.float32)[:, None]
    edge = np.minimum(np.minimum(px, w - 1 - px), py * 0.8)
    spots = np.clip(smooth_noise(h, w, h // 14, max(2, w // 14)) - 0.9, 0, None)
    grain = np.clip(0.6 + 0.5 * rng.standard_normal((h, w)), 0, 1)
    wear = np.clip(np.exp(-edge / 2.6) * spots * grain * 0.6, 0, 0.42)[..., None]
    faded = cloth * 0.55 + np.array([236, 228, 214], np.float32) * 0.45
    cloth = cloth * (1 - wear) + faded * wear
    if band_top is not None:  # seam where the label band meets the cloth
        cloth[band_top - 2:band_top + 1] *= 0.78
    title_a, mark_a = ink_layer(book, w, h)
    for alpha, colour in ((title_a, book["ink"]), (mark_a, book.get("mark_ink", book["ink"]))):
        a = alpha * np.clip(0.93 + 0.05 * tex, 0.8, 1.0)
        ink = np.array(colour, np.float32) * (1 + 0.025 * tex[..., None])
        cloth = cloth * (1 - a[..., None]) + ink * a[..., None]
    cloth *= shade_profile(w, h, book["slope"])[..., None]
    return np.clip(cloth, 0, 255), rounded_mask(h, w, 16, 11)


def main():
    bg = np.empty((H, W, 3), np.float32)
    bg[:] = (251, 250, 247)
    canvas = bg.copy()
    cover = np.zeros((H, W), np.float32)
    gap, side = 5, 4
    rel = np.array([b["w"] for b in BOOKS], np.float32)
    widths = rel / rel.sum() * (W - 2 * side - gap * (len(BOOKS) - 1))
    x = float(side)
    for book, bw in zip(BOOKS, widths):
        x0, w = int(round(x)), int(round(bw))
        top = int(rng.uniform(6, 26))
        bottom = H - int(rng.uniform(5, 12))
        h = bottom - top
        img, m = render_book(book, w, h)
        reg = canvas[top:bottom, x0:x0 + w]
        canvas[top:bottom, x0:x0 + w] = reg * (1 - m[..., None]) + img * m[..., None]
        cover[top:bottom, x0:x0 + w] = np.maximum(cover[top:bottom, x0:x0 + w], m)
        x += bw + gap
    # soft contact shadow in the seams and around the heads
    sh = Image.fromarray((cover * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7))
    shadow = np.asarray(sh, np.float32)[..., None] / 255.0
    bgs = bg * (1 - 0.42 * shadow)
    out = bgs * (1 - cover[..., None]) + canvas * cover[..., None]
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.45))
    arr = np.asarray(im, np.float32) + rng.normal(0, 1.6, (H, W, 1))
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save("shelf.png", optimize=True)


if __name__ == "__main__":
    main()
