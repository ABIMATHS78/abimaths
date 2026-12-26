"""Face landmarks (MediaPipe Face Landmarker, 478 points) for photos and for renders of the stock heads.

The models are free downloads (Apache 2.0), see README.md: face_landmarker.task and, to find a small face in a
full-length photo first, OpenCV's YuNet face detector (face_detection_yunet_2023mar.onnx).
"""
import atexit
import os

import cv2
import numpy as np

MODELS = os.environ.get("PHOTO_FACES_MODELS", os.path.join(os.path.dirname(__file__), "models"))
_lm = None


def _landmarker():
    global _lm
    if _lm is None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "face_landmarker.task")),
                                            num_faces=1, output_facial_transformation_matrixes=True,
                                            output_face_blendshapes=True, min_face_detection_confidence=0.2)
        _lm = (mp, vision.FaceLandmarker.create_from_options(opts))
        atexit.register(_close)
    return _lm


def _close():
    global _lm
    if _lm is not None:
        _lm[1].close()
        _lm = None


def detect(rgb):
    """478 landmarks in pixels (x, y, z; z in pixels too, smaller = nearer the camera), blendshapes, or None."""
    mp, lm = _landmarker()
    h, w = rgb.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[:, :, :3].astype(np.uint8))))
    if not res.face_landmarks:
        return None
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]])
    bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    mat = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else None
    return {"pts": pts, "blend": bs, "matrix": mat}


def face_box(rgb):
    """The largest face in a big photo (x, y, w, h), by YuNet, or None."""
    h, w = rgb.shape[:2]
    s = min(1.0, 1600 / max(h, w))
    small = cv2.resize(rgb, (int(w * s), int(h * s)))
    det = cv2.FaceDetectorYN.create(os.path.join(MODELS, "face_detection_yunet_2023mar.onnx"), "", (small.shape[1], small.shape[0]), 0.6)
    _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return np.array(f[:4]) / s


def detect_photo(rgb):
    """Landmarks of the face in a full-length photo: find it, crop round it (3x the face), detect there.
    Returns the result with points in the full photo's pixels, plus the crop box."""
    box = face_box(rgb)
    if box is None:
        return None
    x, y, bw, bh = box
    cx, cy, side = x + bw / 2, y + bh / 2, max(bw, bh) * 3.0
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(rgb.shape[1], cx + side / 2)), int(min(rgb.shape[0], cy + side / 2))
    crop = rgb[y0:y1, x0:x1]
    # the landmarker is happiest with a face a few hundred pixels across
    k = 768 / max(crop.shape[:2])
    big = cv2.resize(crop, (int(crop.shape[1] * k), int(crop.shape[0] * k)), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    r = detect(big)
    if r is None:
        return None
    r["pts"] = r["pts"] / k + np.array([x0, y0, 0])
    r["box"] = (x0, y0, x1, y1)
    return r


_seg = None


def segment(rgb, box):
    """Per-pixel class confidences (H, W, 6: background, hair, body skin, face skin, clothes, other) of a photo, from
    MediaPipe's multiclass selfie segmenter run on the crop round the face (box), or None without the model."""
    global _seg
    path = os.path.join(MODELS, "selfie_multiclass_256x256.tflite")
    if not os.path.exists(path):
        return None
    import mediapipe as mp
    if _seg is None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        _seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=path), output_confidence_masks=True, output_category_mask=False))
        atexit.register(_seg.close)
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3].astype(np.uint8))
    res = _seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    out = np.zeros(rgb.shape[:2] + (6,), np.float32)
    out[:, :, 0] = 1.0
    out[y0:y1, x0:x1] = np.stack([m.numpy_view().reshape(crop.shape[:2]) for m in res.confidence_masks], 2)
    return out
