"""Build Mojeed's high-top (a flat-topped block of dense coily hair, faded short at the sides and back) in Blender and
export it as a small GLB the home page wears on the head bone (live/person3d.js, look.hightopModel).

    blender -b --python scripts/preview_home/blender/build_hightop.py -- <headdir> <out.glb> [params.json] [--blend out.blend]

<headdir> is export_head.py's output for the companion (the fitted head, page frame: metres, y up, facing +z), so
the hair's lower edge is cut to the scalp exactly. The block: a superellipse in plan, flared a little to the top, a
flat top tilted as it's cut, rounded top edges; where it goes into the head it is cut off along the scalp (the
hairline and the line where the fade starts). Two thin shells over it, cut out by the coil pattern, give it a soft,
fuzzy outline. Textures (colour, normal, the shells' cut-out) are a tileable coil pattern made here with numpy.
Everything is in the page's rest frame, so the page only has to attach it to the head bone.
"""
import json
import math
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hightop_cut  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
HEAD, OUT = argv[0], argv[1]
P = dict(
    zf=0.104, zb=-0.100,          # front and back of the block at its base (page z, metres)
    a=0.082,                      # half width at the base
    flare=0.03,                   # how much wider (and deeper) the top is than the base
    n=3.2,                        # superellipse exponent of the plan (2: ellipse, higher: boxier)
    ytop=1.836, tilt=0.06,        # height of the flat top at the block's middle; rise per metre towards the front
    rtop=0.013,                   # radius of the rounded top edges
    ybot=1.70,                    # the flare and tilt are measured from here
    ycut_front=1.762, ycut_side=1.752, ycut_back=1.735, cut_pow=2,   # the hair's cut edge round the head
    taper=0.016, min_thick=0.004, # how high the hair takes to stand out from the scalp to its walls; thinnest hair
    c0=[0.0, 1.70, 0.0],          # centre the scalp is found from
    sink=0.0015,                  # how far the cut edge sits under the scalp
    shells=[0.0016, 0.0034], shell_min=0.006,
    tile=0.03,                    # metres of hair per texture repeat
    texres=256, base=[13, 10, 9], tip=[44, 35, 29],
    seed=11,
)
for a in argv[2:]:
    if a.endswith(".json"):
        P.update(json.load(open(a)))
BLEND = argv[argv.index("--blend") + 1] if "--blend" in argv else None

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def bl(v):  # page (x, y up, z front) -> Blender (x, -z, y)
    return mathutils.Vector((v[0], -v[2], v[1]))


# ------------------------------------------------------------------ the head (for the scalp)
bpy.ops.wm.obj_import(filepath=HEAD + "/head.obj", forward_axis="NEGATIVE_Z", up_axis="Y")
head = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = head
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
dg = bpy.context.evaluated_depsgraph_get()
bvh = BVHTree.FromObject(head, dg)
C0 = bl(P["c0"])


def scalp(v):
    """Distance from C0 to the scalp along the ray through v (Blender coords), and the hit point."""
    d = (v - C0)
    if d.length < 1e-9:
        return None, None
    d.normalize()
    hit = bvh.ray_cast(C0 + d * 0.4, -d, 0.6)       # from outside, inwards: the outermost surface
    if hit[0] is None:
        return None, None
    return (hit[0] - C0).length, hit[0]


# ------------------------------------------------------------------ the block, as rings
# Each ring goes round the block at one height. Near the bottom the rings hug the scalp (the hair's cut edge, at
# y_cut round the head: the hairline at the front, where the fade starts at the sides and back) and widen into the
# block's walls over `taper`; above, the walls, the rounded top edge and the flat top.
N = P.get("N", 72)                      # points round each ring
zc = (P["zf"] + P["zb"]) / 2
b0 = (P["zf"] - P["zb"]) / 2
H = P["ytop"] - P["ybot"]


def ring_pt(t, a, b, n):
    c, s = math.cos(t), math.sin(t)
    x = a * math.copysign(abs(c) ** (2 / n), c)
    z = b * math.copysign(abs(s) ** (2 / n), s)
    return x, z


def y_cut(t):
    """The cut at the angle t round the block's axis (x = cos t, z - zc = sin t): hightop_cut.py, as the texture's."""
    return float(hightop_cut.ycut(math.cos(t), zc + math.sin(t), P))


def scalp_h(x, y, z):
    """Horizontal distance from the block's axis (0, y, zc) to the scalp, towards (x, z); None above the head."""
    d = mathutils.Vector((x, 0, z - zc))
    if d.length < 1e-9:
        return None
    d.normalize()
    o = mathutils.Vector((0, y, zc))
    hit = bvh.ray_cast(bl(o + d * 0.4), bl(-d), 0.4)
    if hit[0] is None:
        return None
    hp = hit[0]
    return math.hypot(hp.x, -hp.y - zc)


def smooth(e0, e1, x):
    u = min(1, max(0, (x - e0) / (e1 - e0)))
    return u * u * (3 - 2 * u)


# "flush": the hair grows out of the scalp. Round the head, the walls rise straight up from where the scalp is widest
# at and just above the cut (plus `proud`), so the block is never wider than the head under it (no brim) and its
# lower edge meets the scalp; the skull curving in above the cut is filled by the hair standing up. The plan is
# that outline, smoothed round the head (`plan_smooth`, in ring points) and made a little boxier (`box`: 0 none, 1
# a full superellipse of exponent n with the same extents, only ever pushed out by `box_max`).
FLUSH = bool(P.get("flush"))
if FLUSH:
    rb, rc = [], []
    for i in range(N):
        t = 2 * math.pi * i / N
        c, s_ = math.cos(t), math.sin(t)
        yc = y_cut(t) - P.get("drop", 0.0)
        rr = []
        for k in range(int(P.get("flush_span", 0.012) / 0.001) + 1):
            r_ = scalp_h(c, yc + 0.001 * k, zc + s_)
            if r_ is not None:
                rr.append(r_)
        r0 = scalp_h(c, yc, zc + s_)
        rc.append(r0 if r0 is not None else (max(rr) if rr else P["a"]))
        rb.append(max(rr) if rr else rc[-1])
    rb, rc = np.array(rb), np.array(rc)
    ks = P.get("plan_smooth", 2.0)
    if ks > 0:
        kk = np.exp(-0.5 * (np.arange(-8, 9) / ks) ** 2); kk /= kk.sum()
        rb = np.convolve(np.r_[rb[-8:], rb, rb[:8]], kk, "same")[8:-8]
    if P.get("box", 0) > 0:
        tt = 2 * math.pi * np.arange(N) / N
        ax_, bx_ = (rb * np.abs(np.cos(tt))).max(), (rb * np.abs(np.sin(tt))).max()
        sup = np.array([math.hypot(*ring_pt(t, ax_, bx_, P["n"])) for t in tt])
        rb = rb + np.clip((sup - rb) * P["box"], 0, P.get("box_max", 0.004))
    rb = rb + P.get("proud", 0.0)
    print("flush plan: half width", round(float(rb[0]), 4), "front", round(float(rb[N // 4]), 4), "back", round(float(rb[3 * N // 4]), 4))

# the profile above the cut: rows at fractions of the way from the cut up the walls, then the top edge, the top
NW = P.get("NW", 22)
amin = min(P["a"], b0) * (1 + P["flare"])
rows = []                                # (kind, value)
for j in range(NW):
    rows.append(("wall", (j / NW) ** 1.35))
for j in range(8):
    rows.append(("edge", math.pi / 2 * j / 8))
for j in range(8):
    rows.append(("top", (j / 8) ** 0.85))
LUMP, LUMP_Y = P.get("lump", 0.0), P.get("lump_y", 0.0)
_lr = np.random.default_rng(P["seed"] + 7)
_LT = [(f, _lr.uniform(0, 2 * math.pi), _lr.uniform(-1, 1) * 2 * math.pi / 0.05) for f in (4, 6, 9, 13, 19, 27)]
_LT_N = math.sqrt(sum(1 / f for f, _, _ in _LT) / 2)
_LXZ = [(_lr.uniform(0, 2 * math.pi), 2 * math.pi / w * math.cos(a), 2 * math.pi / w * math.sin(a))
        for w, a in zip((0.07, 0.05, 0.035, 0.025, 0.018), _lr.uniform(0, math.pi, 5))]


def lump_t(t, y):
    """Smooth noise round the head (whole cycles in t) and up it, about unit spread."""
    return sum(math.sin(f * t + ph + ky * y) / math.sqrt(f) for f, ph, ky in _LT) / _LT_N


def lump_xz(x, z):
    return sum(math.sin(ph + kx * x + kz * z) for ph, kx, kz in _LXZ) / math.sqrt(len(_LXZ) / 2)


verts, grid, vlen, shade = [], [], [], []
for kind, val in rows:
    row = []
    for i in range(N):
        t = 2 * math.pi * i / N
        x0, z0 = ring_pt(t, P["a"], b0, P["n"])
        # the cut by the point's own direction (as refine_texture.py), the hair's own edge `drop` lower: it overlaps the
        # dense top of the painted fade, so no scalp shows between them as the face moves under it (brows, talk)
        yc = y_cut(t if FLUSH else math.atan2(z0, x0)) - P.get("drop", 0.0)
        wall_top = P["ytop"] - P["rtop"]
        if kind == "wall":
            y = yc + (wall_top - yc) * val
            inset = 0.0
        elif kind == "edge":
            y = wall_top + P["rtop"] * math.sin(val)
            inset = P["rtop"] * (1 - math.cos(val))
        else:
            y = P["ytop"]
            inset = P["rtop"] + (amin * 0.97 - P["rtop"]) * val
        if FLUSH:
            # straight up from the scalp's outline, flaring a little (`flare` over the wall's height); just above the
            # cut, from the scalp itself out to the wall over `taper` (where the widest scalp is above the cut)
            k = 1 + P["flare"] * min(1.0, max(0.0, (y - yc) / max(wall_top - yc, 1e-4)))
            r = max(rb[i] * k - inset, 0.002)
            if kind == "top":   # the flat top: in to the middle by the same fraction all round
                r = max((rb[i] * k - P["rtop"]) * (1 - 0.97 * val), 0.002)
            if kind == "wall":
                u = min(1.0, max(0.0, (y - yc) / P["taper"]))
                r = rc[i] - P["sink"] + (r - rc[i] + P["sink"]) * (1 - (1 - u) ** 2)
                rs = scalp_h(math.cos(t), y, zc + math.sin(t))
                if rs is not None:
                    r = max(r, rs + P.get("proud", 0.0) * min(1.0, (y - yc) / 0.002))
            x, z = r * math.cos(t), zc + r * math.sin(t)
        k = 1 + P["flare"] * min(1, max(0, (y - P["ybot"]) / H))
        a, b = max(P["a"] * k - inset, 0.002), max(b0 * k - inset, 0.002)
        if not FLUSH:
            x, z = ring_pt(t, a, b, P["n"])
            z += zc
        r_wall = math.hypot(x, z - zc)
        if kind == "wall" and not FLUSH:
            rs = scalp_h(x, y, z + zc * 0)   # direction from the axis towards the wall point
            if rs is not None:
                u = min(1.0, max(0.0, (y - yc) / P["taper"]))
                if P.get("taper_out"):   # leaving the scalp at an angle, rounding into the wall (no step, no gap)
                    w = 1 - (1 - u) ** 2
                else:
                    w = smooth(0.0, 1.0, u) ** P.get("taper_pow", 1.0)   # from the scalp out to the walls
                r = rs - P["sink"] + (max(r_wall, rs + P["min_thick"]) - rs + P["sink"]) * w
                # out of the scalp straight away above the cut (else the scalp shows between the cut and the hair)
                r = max(r, rs + P.get("proud", 0.0) * min(1.0, (y - yc) / 0.002))
                x, z = x * r / r_wall, zc + (z - zc) * r / r_wall
        # the top tilted (higher at the front), the walls following it up from the cut (which stays where it is: at the
        # cut the hair meets the painted fade exactly)
        yy = y + P["tilt"] * (z - zc) * (val if kind == "wall" else 1.0)
        if kind == "top":                  # a slightly domed top (the photo's is not quite flat)
            yy += P.get("dome", 0.0) * (1 - (1 - val) ** 2)
        # the shade baked into the vertex colour: the hair is darkest where it grows out of the fade (no light gets
        # into it there, and the underside the camera sees from below is not lit), full above
        shade.append(1.0 if kind != "wall" else
                     P.get("ao_min", 1.0) + (1 - P.get("ao_min", 1.0)) * smooth(0.0, P.get("ao_h", 0.02), y - yc))
        # the hair as cut by hand, not turned on a lathe: soft lumps in the walls and the top edge (out from the axis,
        # nothing at the cut where it meets the fade) and in the top's height, smooth and seeded
        if LUMP or LUMP_Y:
            ramp = smooth(0.0, P.get("lump_h", 0.02), y - yc) if kind == "wall" else (1.0 - val if kind == "top" else 1.0)
            if LUMP:
                r0_ = math.hypot(x, z - zc)
                k_ = (r0_ + LUMP * lump_t(t, y) * ramp) / max(r0_, 1e-6)
                x, z = x * k_, zc + (z - zc) * k_
            if LUMP_Y and kind != "wall":
                yy += LUMP_Y * lump_xz(x, z)
        if kind != "wall":   # the top: never closer to the scalp than the thinnest hair (a ray straight down)
            hit = bvh.ray_cast(bl((x, 2.5, z)), mathutils.Vector((0, 0, -1)), 2.0)
            if hit[0] is not None:
                yy = max(yy, hit[0].z + P["min_thick"] * 1.5)
        row.append(len(verts))
        verts.append(bl((x, yy, z)))
    grid.append(row)
top_c = len(verts)
verts.append(bl((0, P["ytop"] + P.get("dome", 0.0), zc)))
shade.append(1.0)

# the UVs: round the block a whole number of repeats; up it, the distance along the surface
per = sum((verts[grid[NW // 2][(i + 1) % N]] - verts[grid[NW // 2][i]]).length for i in range(N))
ku = max(1, round(per / P["tile"]))
vcoord = np.zeros((len(grid), N))
if FLUSH:   # up the walls from one height all round (else the pattern jumps where the cut steps, at the temples)
    vcoord[0] = [(verts[grid[0][i]].z - P["ybot"]) / P["tile"] for i in range(N)]
for j in range(1, len(grid)):
    for i in range(N):
        vcoord[j, i] = vcoord[j - 1, i] + (verts[grid[j][i]] - verts[grid[j - 1][i]]).length / P["tile"]

bm = bmesh.new()
bv = [bm.verts.new(v) for v in verts]
uvl = bm.loops.layers.uv.new("UVMap")
for j in range(len(grid) - 1):
    for i in range(N):
        i2 = (i + 1) % N
        f = bm.faces.new([bv[grid[j][i]], bv[grid[j][i2]], bv[grid[j + 1][i2]], bv[grid[j + 1][i]]])
        for lp, uv in zip(f.loops, [(ku * i / N, vcoord[j, i]), (ku * (i + 1) / N, vcoord[j, i2]),
                                    (ku * (i + 1) / N, vcoord[j + 1, i2]), (ku * i / N, vcoord[j + 1, i])]):
            lp[uvl].uv = uv
jl = len(grid) - 1
vt = vcoord[jl].mean() + amin / P["tile"]
for i in range(N):
    i2 = (i + 1) % N
    f = bm.faces.new([bv[grid[jl][i]], bv[grid[jl][i2]], bv[top_c]])
    for lp, uv in zip(f.loops, [(ku * i / N, vcoord[jl, i]), (ku * (i + 1) / N, vcoord[jl, i2]), (ku * (i + 0.5) / N, vt)]):
        lp[uvl].uv = uv
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)     # facing out (the page draws front faces only)
bm.normal_update()
me = bpy.data.meshes.new("hightop")
bm.to_mesh(me)
hair = bpy.data.objects.new("hightop", me)
sc.collection.objects.link(hair)
for p in me.polygons:
    p.use_smooth = True
if P.get("ao_min", 1.0) < 1.0:
    ca = me.color_attributes.new("Col", "BYTE_COLOR", "POINT")
    sh = np.repeat(np.array(shade, np.float32)[:, None], 4, 1); sh[:, 3] = 1
    ca.data.foreach_set("color", sh.reshape(-1))
    me.color_attributes.active_color = ca
bb = np.array([v.co[:] for v in me.vertices])
print("bbox (blender)", bb.min(0).round(4), bb.max(0).round(4))

# how far above the scalp each vertex of the hair is (for the shells)
hb = bmesh.new(); hb.from_mesh(me)
above = []
for v in hb.verts:
    r, _ = scalp(v.co)
    above.append(9.0 if r is None else (v.co - C0).length - r)
above = np.array(above)

# ------------------------------------------------------------------ textures: a tileable coil pattern
rng = np.random.default_rng(P["seed"])
R = P["texres"]
fx = np.fft.fftfreq(R)[None, :]; fy = np.fft.fftfreq(R)[:, None]
fr = np.sqrt(fx ** 2 + fy ** 2)


def band(lo, hi):
    w = rng.standard_normal((R, R))
    F = np.fft.fft2(w) * np.exp(-((fr - (lo + hi) / 2) / ((hi - lo) / 2)) ** 2)
    x = np.real(np.fft.ifft2(F))
    return (x - x.mean()) / (x.std() + 1e-9)


coil_px = R * P.get("coil", 0.0035) / P["tile"]   # a coil about 3.5 mm across
f0 = 1 / coil_px
cw = P.get("clump_w", 0.25)              # the clumps' weight (coils gathered in tufts, darker between them)
h = 0.6 * band(f0 * 0.7, f0 * 1.3) + 0.3 * band(f0 * 1.6, f0 * 2.6) + cw * band(f0 * 0.2, f0 * 0.5)
h = 1 / (1 + np.exp(-1.8 * h))            # rounded clumps
h = (h - h.min()) / (h.max() - h.min())
base, tip = np.array(P["base"]) / 255, np.array(P["tip"]) / 255
col = base[None, None] + (tip - base)[None, None] * (h[..., None] ** P.get("tip_pow", 2.2))
gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
st = P.get("bump", 4.0)
nrm = np.dstack([-gx * st, gy * st, np.ones_like(h)])
nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
nrm = nrm * 0.5 + 0.5


def image(name, rgba):
    im = bpy.data.images.new(name, R, R, alpha=True)
    im.pixels.foreach_set(np.ascontiguousarray(rgba[::-1].reshape(-1), dtype=np.float32))
    im.pack()
    return im


def rgba(rgb, a=None):
    return np.dstack([rgb, np.ones((R, R)) if a is None else a])


# the colour, with the coil height in alpha: the page cuts the shells out of it (alphaTest), the block ignores it
img_col = image("hightop_col", rgba(col, h))
img_nrm = image("hightop_nrm", rgba(nrm)); img_nrm.colorspace_settings.name = "Non-Color"

m = bpy.data.materials.new("hightop"); m.use_nodes = True
nt = m.node_tree; bs = nt.nodes["Principled BSDF"]
t = nt.nodes.new("ShaderNodeTexImage"); t.image = img_col
if P.get("ao_min", 1.0) < 1.0:     # the colour times the baked shade (exported as the vertex colour COLOR_0)
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs["Factor"].default_value = 1.0
    nt.links.new(t.outputs["Color"], mul.inputs[6]); nt.links.new(vc.outputs["Color"], mul.inputs[7])
    nt.links.new(mul.outputs[2], bs.inputs["Base Color"])
else:
    nt.links.new(t.outputs["Color"], bs.inputs["Base Color"])
nt.links.new(t.outputs["Alpha"], bs.inputs["Alpha"])
m.blend_method = "CLIP"
tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = img_nrm
nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
nt.links.new(tn.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], bs.inputs["Normal"])
bs.inputs["Roughness"].default_value = P.get("rough", 0.82)
bs.inputs["Metallic"].default_value = 0.0
hair.data.materials.append(m)

# how far above the scalp each vertex is (metres), exported as the custom attribute _ABOVE: the page grows the
# fuzzy shells (live/person3d.js) only where the hair stands well off the scalp
att = me.attributes.new("_above", "FLOAT", "POINT")
att.data.foreach_set("value", np.clip(above, 0, 1).astype(np.float32))

if "--preview-shells" in argv:      # the shells in Blender too, as the page grows them (for renders here)
    for i, off in enumerate(P["shells"]):
        sb = bmesh.new(); sb.from_mesh(me); sb.verts.ensure_lookup_table()
        drop = [f for f in sb.faces if min(above[v.index] for v in f.verts) < P["shell_min"]]
        for v in sb.verts:
            v.co = v.co + v.normal * off
        bmesh.ops.delete(sb, geom=drop, context="FACES")
        m2 = bpy.data.meshes.new(f"shell{i}"); sb.to_mesh(m2)
        for p in m2.polygons:
            p.use_smooth = True
        o = bpy.data.objects.new(f"shell{i}", m2); sc.collection.objects.link(o)
        ms = m.copy(); ms.name = f"shell{i}"
        gt = ms.node_tree.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = (0.45, 0.62)[i]
        ms.node_tree.links.new(ms.node_tree.nodes["Image Texture"].outputs["Alpha"], gt.inputs[0])
        ms.node_tree.links.new(gt.outputs[0], ms.node_tree.nodes["Principled BSDF"].inputs["Alpha"])
        o.data.materials.append(ms)

# ------------------------------------------------------------------ export (the head stays out)
bpy.data.objects.remove(head)
for o in sc.objects:
    o.select_set(o.type == "MESH")
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_image_format="WEBP",
                          export_image_quality=P.get("webpq", 75), export_normals=True, export_texcoords=True,
                          export_materials="EXPORT", export_attributes=True, export_vertex_color="ACTIVE", export_apply=True, export_skins=False,
                          export_animations=False, export_yup=True, export_draco_mesh_compression_enable=False)
if BLEND:   # self-contained: the head's texture (no longer used) dropped, the hair's own textures packed in
    for im in list(bpy.data.images):
        if im.users == 0 or not im.packed_file and im.name not in ("hightop_col", "hightop_nrm"):
            bpy.data.images.remove(im)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
print("hightop:", OUT, "verts", len(me.vertices), "faces", len(me.polygons), "ku", ku)
