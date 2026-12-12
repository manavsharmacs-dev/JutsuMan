"""Record samples of a custom gesture.

Usage:
    python record.py <gesture_name>            # e.g. python record.py rock
    python record.py <gesture_name> --seconds 15
"""

import argparse
import csv
import re
import time
from pathlib import Path

import cv2

from features import landmarks_to_features
from tracker import HandTracker, draw_hand

DATA_DIR = Path(__file__).parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Record samples of a custom gesture.")
    parser.add_argument("name", help="gesture name, e.g. rock, ok_sign, or _none")
    parser.add_argument("--seconds", type=float, default=10, help="how long to record (default 10)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_]+", args.name):
        raise SystemExit("Use only letters, numbers and underscores in the gesture name.")

    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"{args.name}.csv"

    tracker = HandTracker(min_confidence=0.5, use_custom=False)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Couldn't open the camera.")

    samples = []
    countdown_end = time.monotonic() + 3
    record_end = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            _, _, landmarks = tracker.process(frame)
            now = time.monotonic()

            if now < countdown_end:
                msg = f"Get ready: {int(countdown_end - now) + 1}"
                color = (0, 255, 255)
            else:
                if record_end is None:
                    record_end = now + args.seconds
                if now >= record_end:
                    break
                if landmarks:
                    samples.append(landmarks_to_features(landmarks))
                msg = f"RECORDING '{args.name}'  {record_end - now:4.1f}s  samples: {len(samples)}"
                color = (0, 0, 255)

            if landmarks:
                draw_hand(frame, landmarks)
            else:
                cv2.putText(frame, "No hand detected", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.putText(frame, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("Record Gesture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Cancelled. Nothing saved.")
                return
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    if not samples:
        print("No samples captured (hand wasn't visible). Nothing saved.")
        return

    with open(out_path, "a", newline="") as f:
        csv.writer(f).writerows(s.tolist() for s in samples)

    total = sum(1 for _ in open(out_path))
    print(f"Saved {len(samples)} samples to {out_path} ({total} total for '{args.name}').")
    print("Record more gestures, or run: python train.py")


if __name__ == "__main__":
    main()
