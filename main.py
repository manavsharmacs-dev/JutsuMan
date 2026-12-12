"""Gesture control: watch the webcam, recognize hand gestures, run mapped actions."""

from pathlib import Path

import cv2
import yaml

from actions import ActionRunner
from gestures import GestureDebouncer
from mouse import AirMouse
from tracker import HandTracker, draw_hand

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    settings = config.get("settings", {})

    tracker = HandTracker(
        min_confidence=settings.get("min_confidence", 0.6),
        custom_confidence=settings.get("custom_confidence", 0.8),
    )
    debouncer = GestureDebouncer(
        hold_seconds=settings.get("hold_seconds", 0.6),
        cooldown_seconds=settings.get("cooldown_seconds", 1.5),
    )
    runner = ActionRunner(config.get("gestures", {}))
    show_preview = settings.get("show_preview", True)

    cap = cv2.VideoCapture(settings.get("camera_index", 0))
    if not cap.isOpened():
        raise SystemExit(
            "Couldn't open the camera. On a Mac, allow camera access for your terminal "
            "in System Settings > Privacy & Security > Camera, then restart the terminal."
        )

    mouse = AirMouse()
    air_mode = False
    last_message = ""
    print("Running. Press q in the preview window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            gesture, score, landmarks = tracker.process(frame)
            fired = debouncer.update(gesture)
            if fired:
                entry = runner.mappings.get(fired) or {}
                msg = ""
                if entry.get("action") == "air_mouse":
                    if not runner.paused:
                        air_mode = not air_mode
                        mouse.reset()
                        msg = "AIR MOUSE ON" if air_mode else "AIR MOUSE OFF"
                elif not air_mode:
                    msg = runner.run(fired)
                if msg:
                    last_message = msg
                    print(f"[{fired}] {msg}")

            if air_mode:
                mouse.update(landmarks)

            if show_preview:
                if landmarks:
                    draw_hand(frame, landmarks, (0, 0, 255) if runner.paused else (0, 255, 0))
                label = f"{gesture} ({score:.0%})" if gesture else "no gesture"
                status = "PAUSED" if runner.paused else ("AIR MOUSE" if air_mode else "ACTIVE")
                cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(frame, status, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255) if runner.paused else (0, 255, 0), 2)
                cv2.putText(frame, last_message, (20, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                progress = debouncer.hold_progress()
                if progress > 0:
                    cv2.rectangle(frame, (20, 95), (20 + int(200 * progress), 105), (255, 255, 0), -1)

                cv2.imshow("Gesture Control", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        mouse.release()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
