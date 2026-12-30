"""Where Mojeed's high-top is cut round the head (page frame: metres, y up, facing +z), shared by build_hightop.py (the
hair's lower edge, in Blender) and refine_texture.py (the fade and the dark scalp under the hair, in the texture), so
the two meet exactly.

With "corner" (degrees round the head from the front, measured from the block's axis at z = zc) the cut is the lined-up
hairline ycut_front across the forehead, stepping to the sides' ycut_side at the temples between corner[0] and
corner[1]; without it, the older smooth blend by sin(angle) ** cut_pow. The back eases to ycut_back.
"""
import numpy as np


def _ss(e0, e1, x):
    u = np.clip((x - e0) / (e1 - e0), 0, 1)
    return u * u * (3 - 2 * u)


def front_weight(x, z, H):
    """1 across the forehead, 0 at the sides and back (numpy arrays or floats)."""
    zc = (H.get("zf", 0.104) + H.get("zb", -0.100)) / 2
    if H.get("corner"):
        phi = np.degrees(np.arctan2(np.abs(x), z - zc))
        return 1 - _ss(H["corner"][0], H["corner"][1], phi)
    s = np.sin(np.arctan2(z - zc, x))
    return np.maximum(0, s) ** H.get("cut_pow", 2)


def back_weight(x, z, H):
    zc = (H.get("zf", 0.104) + H.get("zb", -0.100)) / 2
    s = np.sin(np.arctan2(z - zc, x))
    return np.maximum(0, -s) ** 2


def ycut(x, z, H):
    return H["ycut_side"] + (H["ycut_front"] - H["ycut_side"]) * front_weight(x, z, H) \
        + (H["ycut_back"] - H["ycut_side"]) * back_weight(x, z, H)
