"""Refine a companion's fitted photo face by hand in Blender, and write it back as the page's shape file.

    blender -b --python scripts/preview_home/blender/refine_face.py -- <slug> <stockdir> <fitdir> <out.bin> [--blend f.blend] [--from-blend f.blend]

<stockdir> and <fitdir> are export_head.py's outputs (--stock, and the fitted head). The head is set up with shape
keys: Basis (the stock head), "fit" (fit.py's photo fit) and "refine" (the fit plus the edits in <slug>.json's
"face" list: smooth moves and widenings, each with a soft falloff, mirrored left and right). The .blend can be
saved (--blend) and opened to sculpt the "refine" key by hand; --from-blend writes the .bin from such a file's
"refine" key instead of the listed edits. The .bin is the page's format (live/faces3d/<slug>.bin: Int16 x, y, z
per vertex of the head file's face mesh, centimetres / step, file frame: z up, facing -y), so nothing else changes:
blinking, the smile, the jaw and the brows move the refined face as they did the fitted one.
"""
import json
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
SLUG, STOCK, FIT, OUT = argv[:4]
BLEND = argv[argv.index("--blend") + 1] if "--blend" in argv else None
FROM = argv[argv.index("--from-blend") + 1] if "--from-blend" in argv else None
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, f"{SLUG}.json")))
STEP = 0.002


def read_obj(path):
    return np.array([[float(v) for v in l.split()[1:4]] for l in open(path) if l.startswith("v ")])


def to_bl(P):  # page (x, y up, z front) -> Blender (x, -z, y)
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)


def from_bl(B):
    return np.stack([B[:, 0], B[:, 2], -B[:, 1]], 1)


S, Fp = read_obj(STOCK + "/head.obj"), read_obj(FIT + "/head.obj")


def smooth(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def apply_edits(P, edits):
    """The listed edits on positions P (page frame). Falloffs are measured on the fitted face, so edits don't
    interact through each other's moves."""
    Q = P.copy()
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    for e in edits:
        if e["op"] == "move":           # a soft move round a point (mirrored to the other side unless on the middle
            # or "one_side")
            for sx in ([1, -1] if e["at"][0] != 0 and not e.get("one_side") else [1]):
                c = np.array(e["at"]) * [sx, 1, 1]
                r = np.linalg.norm((P - c) / np.array(e.get("scale", [1, 1, 1])), axis=1) / e["r"]
                w = np.clip(1 - r ** 2, 0, 1) ** 2
                Q += w[:, None] * (np.array(e["d"]) * [sx, 1, 1])[None]
        elif e["op"] == "widen":        # x scaled by k about the middle, over a band of heights, the front of the head
            y0, y1, y2, y3 = e["y"]
            w = smooth(y0, y1, y) * (1 - smooth(y2, y3, y)) * smooth(e["z"][0], e["z"][1], z)
            Q[:, 0] += x * (e["k"] - 1) * w
        elif e["op"] == "deepen":       # z moved (forwards > 0) over a band of heights and a width
            y0, y1, y2, y3 = e["y"]
            w = smooth(y0, y1, y) * (1 - smooth(y2, y3, y)) * (1 - smooth(e["x"][0], e["x"][1], np.abs(x))) \
                * smooth(e["z"][0], e["z"][1], z)
            Q[:, 2] += e["d"] * w
    return Q


bpy.ops.wm.read_factory_settings(use_empty=True)
if FROM:
    bpy.ops.wm.open_mainfile(filepath=FROM)
    ob = bpy.data.objects["head"]
    kb = ob.data.shape_keys.key_blocks["refine"]
    R = from_bl(np.array([v.co[:] for v in kb.data]))
else:
    R = apply_edits(Fp, CFG.get("face", []))
    bpy.ops.wm.obj_import(filepath=STOCK + "/head.obj", forward_axis="NEGATIVE_Z", up_axis="Y")
    ob = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.name = "head"
    V = np.array([v.co[:] for v in ob.data.vertices])
    assert len(V) == len(S) and np.abs(from_bl(V) - S).max() < 1e-5, "the OBJ's vertices came in another order"
    ob.shape_key_add(name="Basis")
    for name, P in (("fit", Fp), ("refine", R)):
        k = ob.shape_key_add(name=name, from_mix=False)
        k.data.foreach_set("co", to_bl(P).astype(np.float32).ravel())
    ob.data.shape_keys.key_blocks["refine"].value = 1.0
    img = bpy.data.images.load(FIT + "/head_rgb.png")
    m = bpy.data.materials.new("face"); m.use_nodes = True
    t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = img
    m.node_tree.links.new(t.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    ob.data.materials.clear(); ob.data.materials.append(m)
    if BLEND:   # self-contained: the texture packed in (it opens textured anywhere)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
D = R - S                                                   # page metres
Dfile = np.stack([D[:, 0], -D[:, 2], D[:, 1]], 1) * 100     # file centimetres (z up, facing -y)
q = np.clip(np.round(Dfile / STEP), -32767, 32767).astype("<i2")
open(OUT, "wb").write(q.tobytes())
fit_move = np.linalg.norm(R - Fp, axis=1)
print("refine:", OUT, "verts", len(q), "largest edit (mm)", round(fit_move.max() * 1000, 2), "mean", round(fit_move.mean() * 1000, 3))
