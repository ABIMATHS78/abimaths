"""Read the parts of a Rocketbox head file (live/people/<id>-head.glb) the photo-face pipeline needs.

The files are glTF binaries with KHR_mesh_quantization (normals, UVs and weights as normalised integers) and WebP
textures. Positions are the bind pose in centimetres, z up; the face looks towards -y.
"""
import io
import json
import struct

import numpy as np
from PIL import Image

_DT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def read(path):
    """{'meshes': {name: {'pos', 'normal', 'uv', 'index', 'joints', 'weights', 'material'}}, 'images': [PIL], 'json'}"""
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    off = 20 + n
    bn = struct.unpack("<I", b[off:off + 4])[0]
    binc = b[off + 8:off + 8 + bn]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = np.dtype(_DT[a["componentType"]])
        k = _N[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * k
        raw = np.frombuffer(binc, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * k, offset=start)
        out = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * k), strides=(stride, 1)).copy()
        v = out.view(dt).reshape(a["count"], k)
        if a.get("normalized"):
            v = np.maximum(v.astype(np.float64) / _NORM[a["componentType"]], -1.0)
        return v.squeeze() if k == 1 else v

    meshes = {}
    for node in j["nodes"]:
        if "mesh" not in node:
            continue
        prim = j["meshes"][node["mesh"]]["primitives"][0]
        at = prim["attributes"]
        m = {k: acc(at[a]) for k, a in [("pos", "POSITION"), ("normal", "NORMAL"), ("uv", "TEXCOORD_0"),
                                          ("joints", "JOINTS_0"), ("weights", "WEIGHTS_0")] if a in at}
        m["pos"] = m["pos"].astype(np.float64)
        if "normal" in m:
            nn = m["normal"][:, :3].astype(np.float64)
            m["normal"] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        m["index"] = acc(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim else np.arange(len(m["pos"])).reshape(-1, 3)
        m["material"] = prim.get("material")
        meshes[node["name"]] = m
    images = []
    for im in j.get("images", []):
        bv = j["bufferViews"][im["bufferView"]]
        s = bv.get("byteOffset", 0)
        images.append(Image.open(io.BytesIO(binc[s:s + bv["byteLength"]])).convert("RGBA"))
    # the face material's base colour image
    def base_image(mat):
        if mat is None:
            return None
        t = j["materials"][mat].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if not t:
            return None
        tex = j["textures"][t["index"]]
        src = tex.get("source", tex.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        return src
    for m in meshes.values():
        m["image"] = base_image(m["material"])
    return {"meshes": meshes, "images": images, "json": j}
