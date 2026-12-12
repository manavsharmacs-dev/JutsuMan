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

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading gesture model (first run only)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


CUSTOM_MODEL_PATH = Path(__file__).parent / "models" / "custom_gestures.joblib"


def load_custom_model():
    if not CUSTOM_MODEL_PATH.exists():
        return None
    import joblib
    model = joblib.load(CUSTOM_MODEL_PATH)
    model.n_jobs = 1  # one thread: avoids ~30ms of lag every frame
    custom = [c for c in model.classes_ if c != "_none"]
    print("Custom gestures loaded:", ", ".join(custom) or "(none)")
    return model


# Pinch: thumb tip (4) and index tip (8) closer than this fraction of the
# palm length (wrist 0 -> middle knuckle 9). Lower = fingers must be closer.
PINCH_THRESHOLD = 0.25


def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def is_pinch(landmarks, threshold: float = PINCH_THRESHOLD) -> bool:
    palm = _dist(landmarks[0], landmarks[9])
    if palm == 0:
        return False
    return _dist(landmarks[4], landmarks[8]) / palm < threshold


class HandTracker:
    def __init__(self, min_confidence: float = 0.6, custom_confidence: float = 0.8, use_custom: bool = True):
        self.custom_model = load_custom_model() if use_custom else None
        self.custom_confidence = custom_confidence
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
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int((time.monotonic() - self._start) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self.recognizer.recognize_for_video(mp_image, ts)
        if not result.hand_landmarks:
            return None, 0.0, None

        landmarks = result.hand_landmarks[0]

        if self.custom_model is not None:
            custom_name, custom_score = self._classify_custom(landmarks)
            if custom_name:
                return custom_name, custom_score, landmarks


        if not result.gestures or not result.gestures[0]:
            return None, 0.0, landmarks

        top = result.gestures[0][0]
        name = top.category_name
        if name in ("None", "") or top.score < self.min_confidence:
            return None, top.score, landmarks
        return name, top.score, landmarks

    def _classify_custom(self, landmarks):
        from features import landmarks_to_features
        probs = self.custom_model.predict_proba([landmarks_to_features(landmarks)])[0]
        best = int(probs.argmax())
        name = str(self.custom_model.classes_[best])
        if name == "_none" or probs[best] < self.custom_confidence:
            return None, 0.0
        return name, float(probs[best])

    def close(self):
        self.recognizer.close()


def draw_hand(frame, landmarks, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 255), -1)
