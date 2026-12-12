"""Air mouse: your index fingertip moves the cursor, a thumb+middle pinch clicks.

- Tap (quick pinch and release)  -> click
- Pinch and hold, then move      -> drag
- Two quick taps                  -> double-click
"""

import pyautogui

pyautogui.PAUSE = 0

# Only this middle part of the camera view maps to your whole screen.
# Shrink the range to need even less hand movement.
REGION_X = (0.2, 0.8)
REGION_Y = (0.15, 0.75)

SMOOTHING = 0.35        # lower = smoother but laggier, higher = snappier but shakier
DEADZONE_PX = 2         # ignore tiny jitters smaller than this
PINCH_ON = 0.22         # how close thumb and middle must get to start a click
PINCH_OFF = 0.32        # how far apart they must open to let go

INDEX_TIP, THUMB_TIP, MIDDLE_TIP, WRIST, MIDDLE_KNUCKLE = 8, 4, 12, 0, 9


def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def _map(value, lo, hi, size):
    t = (value - lo) / (hi - lo)
    t = min(max(t, 0.0), 1.0)
    return t * (size - 1)


class AirMouse:
    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()
        self.x = self.y = None
        self.pressed = False

    def update(self, landmarks):
        if landmarks is None:
            return self.release()

        tip = landmarks[INDEX_TIP]
        tx = _map(tip.x, *REGION_X, self.screen_w)
        ty = _map(tip.y, *REGION_Y, self.screen_h)

        if self.x is None:
            self.x, self.y = tx, ty
        else:
            self.x += (tx - self.x) * SMOOTHING
            self.y += (ty - self.y) * SMOOTHING

        # Stay away from the exact corners (pyautogui's emergency stop).
        x = int(min(max(self.x, 2), self.screen_w - 3))
        y = int(min(max(self.y, 2), self.screen_h - 3))
        cur_x, cur_y = pyautogui.position()
        if abs(x - cur_x) > DEADZONE_PX or abs(y - cur_y) > DEADZONE_PX:
            pyautogui.moveTo(x, y)

        palm = _dist(landmarks[WRIST], landmarks[MIDDLE_KNUCKLE]) or 1e-6
        pinch = _dist(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]) / palm

        if not self.pressed and pinch < PINCH_ON:
            pyautogui.mouseDown()
            self.pressed = True
            return "down"
        if self.pressed and pinch > PINCH_OFF:
            pyautogui.mouseUp()
            self.pressed = False
            return "up"
        return None

    def release(self):
        if self.pressed:
            pyautogui.mouseUp()
            self.pressed = False
            return "up"
        return None

    def reset(self):
        self.release()
        self.x = self.y = None
