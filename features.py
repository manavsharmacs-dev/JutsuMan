"""Turns MediaPipe's 21 hand landmarks into numbers a model can learn from.

Raw landmarks depend on where your hand is in the frame and how close it is to
the camera. We remove both, so the model only learns the *shape* of your hand:
  1. Move the wrist to (0, 0, 0)            -> position doesn't matter
  2. Divide by the hand's size              -> distance from camera doesn't matter
"""

import numpy as np

NUM_FEATURES = 21 * 3


def landmarks_to_features(landmarks) -> np.ndarray:
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts -= pts[0]                                   # wrist becomes the origin
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts /= scale
    return pts.flatten()
