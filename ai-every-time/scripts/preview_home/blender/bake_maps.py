"""Bake where each texel of a head's texture lies on the head (page frame, metres) and its normal, with Blender.

    blender -b --python scripts/preview_home/blender/bake_maps.py -- <headdir> [res]

Writes <headdir>/pos.npy and nrm.npy (res x res x 3, float32, image rows top to bottom as the texture file; NaN
where no part of the head is mapped). refine_texture.py paints the fade with them.
"""
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
HD = argv[0]
RES = int(argv[1]) if len(argv) > 1 else 1024
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.wm.obj_import(filepath=HD + "/head.obj", forward_axis="NEGATIVE_Z", up_axis="Y")
ob = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = ob
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 1
out = {}
for kind in ("pos", "nrm"):
    img = bpy.data.images.new(kind, RES, RES, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    m = bpy.data.materials.new(kind); m.use_nodes = True
    nt = m.node_tree; nt.nodes.remove(nt.nodes["Principled BSDF"])
    g = nt.nodes.new("ShaderNodeNewGeometry"); em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(g.outputs["Position" if kind == "pos" else "Normal"], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs[0])
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; nt.nodes.active = t
    ob.data.materials.clear(); ob.data.materials.append(m)
    img.pixels.foreach_set(np.full(RES * RES * 4, np.nan, np.float32))   # unmapped texels stay NaN
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=False)
    a = np.empty(RES * RES * 4, np.float32); img.pixels.foreach_get(a)
    a = a.reshape(RES, RES, 4)[::-1, :, :3]                      # Blender's rows go bottom to top
    a = np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)          # Blender (x, y, z) -> page (x, z, -y)
    np.save(f"{HD}/{kind}.npy", a.astype(np.float32))
    print(kind, np.isfinite(a[..., 0]).mean())
