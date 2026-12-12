"""Background camera reader: always has the newest frame ready."""

import threading

import cv2


class CameraStream:
    def __init__(self, index: int = 0):
        self.index = index
        self.cap = None
        self.frame = None
        self.seq = 0
        self.running = False
        self.error = None
        self._thread = None
        self._cond = threading.Condition()

    def open(self):
        try:
            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                raise RuntimeError(
                    "Couldn't open the camera. On a Mac, allow camera access for your terminal "
                    "in System Settings > Privacy & Security > Camera, then restart the terminal."
                )
            self.cap = cap
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as e:
            self.error = e

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                continue
            with self._cond:
                self.frame = frame
                self.seq += 1
                self._cond.notify_all()

    def read(self, last_seq: int, timeout: float = 1.0):
        with self._cond:
            self._cond.wait_for(lambda: self.seq != last_seq or not self.running, timeout)
            return self.seq, self.frame

    def close(self):
        self.running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.frame = None
