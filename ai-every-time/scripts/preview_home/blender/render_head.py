"""Render a head (export_head.py's OBJ) in Blender, optionally wearing a high-top GLB, at a given turn of the head.

    blender -b --python scripts/preview_home/blender/render_head.py -- '<json>'

json: {"head": dir, "hair": glb or null, "out": png, "res": 640, "yaw": 0, "pitch": 0, "roll": 0,
       "ortho": 0.34, "center": [0, 1.70, 0] (page frame, metres), "lit": true, "bg": [1,1,1], "samples": 16,
       "mask": false (true: hair white on black, head black: a silhouette mask)}
The camera is orthographic, looking at the face (page frame +z towards the viewer). The head turns about
"center" (yaw: to the viewer's right for > 0... as the page's yaw: positive turns the face to its own left).
"""
import json
import math
import sys

import bpy
import mathutils

A = json.loads(sys.argv[sys.argv.index("--") + 1])


def page_to_bl(v):  # page (x, y up, z front) -> Blender (x, -z, y)
    return mathutils.Vector((v[0], -v[2], v[1]))


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.wm.obj_import(filepath=A["head"] + "/head.obj", forward_axis="NEGATIVE_Z", up_axis="Y")
head = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = head
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mat = bpy.data.materials.new("headmat"); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes["Principled BSDF"]
img = bpy.data.images.load(A["head"] + "/" + A.get("tex", "head_rgb.png"))
tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = img
gain = nt.nodes.new("ShaderNodeMixRGB"); gain.blend_type = "MULTIPLY"; gain.inputs[0].default_value = 1
gain.inputs[2].default_value = A.get("gain", [1, 1, 1]) + [1]
nt.links.new(tx.outputs[0], gain.inputs[1]); nt.links.new(gain.outputs[0], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.6
head.data.materials.clear(); head.data.materials.append(mat)
bpy.ops.object.shade_smooth()

parts = [head]
if A.get("hair"):
    bpy.ops.import_scene.gltf(filepath=A["hair"])
    parts += [o for o in bpy.context.selected_objects if o.type == "MESH"]
    for o in parts[1:]:      # the page draws the block opaque (its alpha is for the shells): so here too
        for ms in o.data.materials:
            for ln in list(ms.node_tree.links):
                if ln.to_socket.name == "Alpha":
                    ms.node_tree.links.remove(ln)
            ms.blend_method = "OPAQUE"
    for o in list(bpy.context.selected_objects):
        if o.type != "MESH" and o.parent is None:
            pass

if A.get("mask"):
    black = bpy.data.materials.new("k"); black.use_nodes = True
    black.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1)
    black.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1
    white = bpy.data.materials.new("w"); white.use_nodes = True
    nw = white.node_tree; nw.nodes.remove(nw.nodes["Principled BSDF"]); em = nw.nodes.new("ShaderNodeEmission")
    em.inputs[1].default_value = 1; nw.links.new(em.outputs[0], nw.nodes["Material Output"].inputs[0])
    for o in parts:
        o.data.materials.clear(); o.data.materials.append(black if o is head else white)

# turn the head about the centre: an empty parent
c = page_to_bl(A.get("center", [0, 1.70, 0]))
piv = bpy.data.objects.new("piv", None); sc.collection.objects.link(piv); piv.location = c
bpy.context.view_layer.update()
for o in parts:
    mw = o.matrix_world.copy(); o.parent = piv; o.matrix_world = mw
# page yaw about +y (up) = Blender +z; pitch about page +x (positive pitch: chin down) = Blender +x
piv.rotation_mode = "XYZ"
piv.rotation_euler = (A.get("pitch", 0), A.get("roll", 0), A.get("yaw", 0))
if A.get("rot"):  # a rotation in the page frame (rows), turned into Blender's frame
    Pm = mathutils.Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
    piv.rotation_mode = "QUATERNION"
    piv.rotation_quaternion = (Pm @ mathutils.Matrix(A["rot"]) @ Pm.inverted()).to_quaternion()

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = "ORTHO"; cam.data.ortho_scale = A.get("ortho", 0.34)
cam.location = c + mathutils.Vector((0, -2.0, 0)); cam.rotation_euler = (math.pi / 2, 0, 0)
cam.data.clip_end = 10

w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
bg = A.get("bg", [1, 1, 1])
w.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.6, 0.62, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.0 if A.get("mask") else 0.8
if A.get("lit", True) and not A.get("mask"):
    for loc, e in (((0.6, -1.5, 2.6), 3.0), ((-1.2, -1.0, 1.9), 1.2), ((0, 1.5, 2.2), 1.5)):
        l = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN")); sc.collection.objects.link(l)
        l.data.energy = e; d = mathutils.Vector(loc).normalized()
        l.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = A.get("samples", 16)
sc.cycles.use_denoising = False
sc.render.resolution_x = sc.render.resolution_y = A.get("res", 640)
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
sc.render.filepath = A["out"]
bpy.ops.render.render(write_still=True)
