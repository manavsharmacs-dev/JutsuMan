"""Wraps MediaPipe's Gesture Recognizer: frame in, (gesture, confidence, landmarks) out."""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "gesture_recognizer.task"

# Pairs of landmark indices that form the hand skeleton (for drawing).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


def ensure_model() -> Path:
    """Download the gesture model the first time the program runs (~8 MB)."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading gesture model (first run only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model saved to", MODEL_PATH)
    return MODEL_PATH


class HandTracker:
    def __init__(self, min_confidence: float = 0.6):
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=0.5,
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        self.min_confidence = min_confidence
        self._start = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr):
        """Returns (gesture_name or None, confidence, landmarks or None)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps.
        ts = int((time.monotonic() - self._start) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self.recognizer.recognize_for_video(mp_image, ts)
        if not result.hand_landmarks:
            return None, 0.0, None

        landmarks = result.hand_landmarks[0]
        if not result.gestures or not result.gestures[0]:
            return None, 0.0, landmarks

        top = result.gestures[0][0]
        name = top.category_name
        if name in ("None", "") or top.score < self.min_confidence:
            return None, top.score, landmarks
        return name, top.score, landmarks

    def close(self):
        self.recognizer.close()


def draw_hand(frame, landmarks, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 255), -1)
