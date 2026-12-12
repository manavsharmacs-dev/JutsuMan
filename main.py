"""Gesture control: watch the webcam, recognize hand gestures, run mapped actions.

Signals (sent by menubar.py):
  SIGUSR1 = pause  (camera off, models stay loaded so resuming is instant)
  SIGUSR2 = resume (camera back on)
  SIGINT  = quit
"""

import time

START = time.perf_counter()

import signal  # noqa: E402
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import yaml  # noqa: E402

from actions import ActionRunner  # noqa: E402
from camera import CameraStream  # noqa: E402
from gestures import GestureDebouncer  # noqa: E402
from motion import SwipeDetector  # noqa: E402
from mouse import AirMouse  # noqa: E402
from tracker import HandTracker, draw_hand  # noqa: E402

CONFIG_PATH = Path(__file__).parent / "config.yaml"

state = {"sleeping": False}


def _on_pause(*_):
    state["sleeping"] = True


def _on_resume(*_):
    state["sleeping"] = False


def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def main():
    signal.signal(signal.SIGUSR1, _on_pause)
    signal.signal(signal.SIGUSR2, _on_resume)

    config = load_config()
    settings = config.get("settings", {})
    camera_index = settings.get("camera_index", 0)

    # Fix 1: open the camera WHILE the models load.
    stream = CameraStream(camera_index)
    opener = threading.Thread(target=stream.open, daemon=True)
    opener.start()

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
    mouse = AirMouse()
    swipes = SwipeDetector()

    opener.join()
    if stream.error:
        raise SystemExit(str(stream.error))

    air_mode = False
    last_message = ""
    last_seq = 0
    camera_on = True
    ready_logged = False
    fps_frames, fps_start = 0, None
    print("Running.", flush=True)

    try:
        while True:
            # Fix 3: sleep/wake without reloading anything.
            if state["sleeping"]:
                if camera_on:
                    mouse.reset()
                    air_mode = False
                    stream.close()
                    camera_on = False
                    if show_preview:
                        cv2.destroyAllWindows()
                    print("Paused (camera off).", flush=True)
                time.sleep(0.1)
                continue
            if not camera_on:
                t = time.perf_counter()
                stream.open()
                if stream.error:
                    raise SystemExit(str(stream.error))
                camera_on = True
                last_seq = 0
                print(f"Resumed in {time.perf_counter() - t:.2f}s", flush=True)

            # Fix 2: the background thread already has the next frame waiting.
            seq, frame = stream.read(last_seq)
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            frame = cv2.flip(frame, 1)

            gesture, score, landmarks = tracker.process(frame)

            if not ready_logged:
                print(f"Ready in {time.perf_counter() - START:.2f}s", flush=True)
                ready_logged = True
                fps_start = time.perf_counter()
            elif fps_start is not None:
                fps_frames += 1
                if fps_frames == 90:
                    fps = fps_frames / (time.perf_counter() - fps_start)
                    print(f"Running at {fps:.1f} frames/sec", flush=True)
                    fps_start = None

            swipe = None if air_mode else swipes.update(landmarks)
            if air_mode:
                fired = debouncer.update(gesture)
            elif swipe:
                debouncer.update(None)
                fired = swipe
            else:
                fired = debouncer.update(gesture if swipes.is_still() else None)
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
                    print(f"[{fired}] {msg}", flush=True)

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
        stream.close()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
