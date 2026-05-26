import cv2
import numpy as np
from collections import deque


class VideoEngine:
    def __init__(self, source, frame_skip: int = 3, buffer_seconds: int = 5):
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_skip = frame_skip
        self.buffer: deque = deque(maxlen=int(self.fps * buffer_seconds))
        self.frame_count = 0

    @property
    def effective_fps(self) -> float:
        return self.fps / self.frame_skip

    def read_frame(self) -> tuple:
        """
        Returns (ok, frame, should_process).
        Appends every frame to buffer regardless of skip.
        should_process=True every frame_skip-th frame.
        """
        ok, frame = self.cap.read()
        if not ok:
            return False, None, False

        self.buffer.append(frame.copy())
        self.frame_count += 1

        should_process = (self.frame_count % self.frame_skip) == 0
        return True, frame, should_process

    def get_buffer_frames(self) -> list:
        return list(self.buffer)

    def release(self):
        self.cap.release()
