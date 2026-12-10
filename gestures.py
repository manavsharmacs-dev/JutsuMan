"""Turns a noisy stream of per-frame gestures into deliberate triggers.

A gesture only fires once it has been held steadily for `hold_seconds`,
then nothing can fire again until `cooldown_seconds` have passed. Holding
a gesture fires it once; you have to drop it and make it again to repeat.
"""

import time


class GestureDebouncer:
    def __init__(self, hold_seconds: float = 0.6, cooldown_seconds: float = 1.5, clock=time.monotonic):
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._current = None
        self._since = 0.0
        self._fired_current = False
        self._last_fire = -1e9

    def update(self, gesture):
        """Feed the gesture seen this frame (or None). Returns a gesture name when it should fire."""
        now = self.clock()

        if gesture != self._current:
            self._current = gesture
            self._since = now
            self._fired_current = False
            return None

        if (
            gesture is not None
            and not self._fired_current
            and now - self._since >= self.hold_seconds
            and now - self._last_fire >= self.cooldown_seconds
        ):
            self._fired_current = True
            self._last_fire = now
            return gesture
        return None

    def hold_progress(self) -> float:
        """0–1 progress toward firing the current gesture (for the on-screen bar)."""
        if self._current is None or self._fired_current:
            return 0.0
        return min(1.0, (self.clock() - self._since) / self.hold_seconds)
