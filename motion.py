"""Motion gestures: swipes, detected from how fast and far your palm moves.

Gesture names for config.yaml: Swipe_Left, Swipe_Right, Swipe_Up, Swipe_Down
"""

import time
from collections import deque

WINDOW = 0.4          # seconds: how quickly the swipe must happen
MIN_DIST_X = 0.25     # fraction of the frame width a left/right swipe must cover
MIN_DIST_Y = 0.25     # fraction of the frame height an up/down swipe must cover
DIRECTNESS = 2.0      # main direction must be this many times bigger than the other
COOLDOWN = 0.8        # seconds before another swipe can fire
STILL_SPEED = 0.6     # palm speed below which the hand counts as "still"

PALM_POINTS = (0, 5, 9, 13, 17)


def palm_center(landmarks):
    xs = [landmarks[i].x for i in PALM_POINTS]
    ys = [landmarks[i].y for i in PALM_POINTS]
    return sum(xs) / len(xs), sum(ys) / len(ys)


class SwipeDetector:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.history = deque()
        self.last_fire = -1e9
        self.speed = 0.0

    def update(self, landmarks):
        now = self.clock()
        if landmarks is None:
            self.history.clear()
            self.speed = 0.0
            return None

        x, y = palm_center(landmarks)
        self.history.append((now, x, y))
        while self.history and now - self.history[0][0] > WINDOW:
            self.history.popleft()

        recent = [p for p in self.history if now - p[0] <= 0.1]
        if len(recent) >= 2 and recent[-1][0] > recent[0][0]:
            dt = recent[-1][0] - recent[0][0]
            self.speed = ((recent[-1][1] - recent[0][1]) ** 2 + (recent[-1][2] - recent[0][2]) ** 2) ** 0.5 / dt
        else:
            self.speed = 0.0

        if len(self.history) < 3 or now - self.last_fire < COOLDOWN:
            return None

        _, x0, y0 = self.history[0]
        dx, dy = x - x0, y - y0
        swipe = None
        if abs(dx) >= MIN_DIST_X and abs(dx) >= DIRECTNESS * abs(dy):
            swipe = "Swipe_Right" if dx > 0 else "Swipe_Left"
        elif abs(dy) >= MIN_DIST_Y and abs(dy) >= DIRECTNESS * abs(dx):
            swipe = "Swipe_Down" if dy > 0 else "Swipe_Up"

        if swipe:
            self.last_fire = now
            self.history.clear()
        return swipe

    def is_still(self) -> bool:
        return self.speed < STILL_SPEED
