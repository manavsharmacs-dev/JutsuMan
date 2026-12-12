"""Measure where JutsuMan's startup time (and per-frame time) goes."""

import time

T0 = time.perf_counter()
results = []


def stage(name, fn):
    t = time.perf_counter()
    try:
        value = fn()
        ok = True
    except Exception as e:
        value, ok = None, False
        name += f"  (FAILED: {type(e).__name__}: {e})"
    results.append((name, time.perf_counter() - t))
    return value if ok else None


cv2 = stage("import cv2 (OpenCV)", lambda: __import__("cv2"))
stage("import mediapipe", lambda: __import__("mediapipe"))
stage("import mediapipe vision tasks", lambda: __import__("mediapipe.tasks.python.vision"))
stage("import pyautogui", lambda: __import__("pyautogui"))
yaml = stage("import yaml", lambda: __import__("yaml"))

import tracker as tracker_mod  # noqa: E402

config = stage("read config.yaml", lambda: yaml.safe_load(open("config.yaml")))
custom = stage("load custom model (sklearn + joblib)", tracker_mod.load_custom_model)
tracker = stage("create hand tracker (MediaPipe model)", lambda: tracker_mod.HandTracker(use_custom=False))
if tracker is not None:
    tracker.custom_model = custom

cap = stage("open camera", lambda: cv2.VideoCapture(0))


def first_frame():
    for _ in range(100):
        ok, frame = cap.read()
        if ok:
            return frame
    raise RuntimeError("camera returned no frames")


frame = stage("get first camera frame", first_frame) if cap is not None else None
if frame is not None and tracker is not None:
    stage("first hand recognition", lambda: tracker.process(cv2.flip(frame, 1)))

startup_total = time.perf_counter() - T0

read_t = rec_t = 0.0
frames = 0
if cap is not None and tracker is not None and frame is not None:
    for _ in range(60):
        t = time.perf_counter()
        ok, frame = cap.read()
        read_t += time.perf_counter() - t
        if not ok:
            continue
        t = time.perf_counter()
        tracker.process(cv2.flip(frame, 1))
        rec_t += time.perf_counter() - t
        frames += 1
    cap.release()

print("\n=== JutsuMan startup profile ===\n")
for name, secs in results:
    print(f"  {name:45s} {secs:6.2f}s  {'█' * int(secs * 20)}")
print(f"\n  {'TOTAL until gestures work':45s} {startup_total:6.2f}s")

if frames:
    print("\n=== While running (average per frame) ===\n")
    print(f"  {'camera read':45s} {read_t / frames * 1000:6.1f} ms")
    print(f"  {'hand + gesture recognition':45s} {rec_t / frames * 1000:6.1f} ms")
    print(f"  {'≈ frames per second':45s} {frames / (read_t + rec_t):6.1f}")

slowest = sorted(results, key=lambda r: -r[1])[:3]
print("\nSlowest stages:", ", ".join(f"{n.split('  (')[0]} ({s:.2f}s)" for n, s in slowest))
