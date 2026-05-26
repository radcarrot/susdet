from collections import deque
import math


class WristMotionTracker:
    """
    Tracks wrist position history per person.
    Computes velocity and "moving toward target" direction tests.

    Used to enrich concealment alerts with motion context:
      - Was the wrist moving toward the bag in the last N frames?
      - How fast was it moving?
    Also useful as a future gate (e.g. only fire concealment if a recent
    approach motion was detected).
    """

    def __init__(self, history_seconds: float = 2.0, effective_fps: float = 10.0):
        self.history_frames = max(2, int(history_seconds * effective_fps))
        # track_id -> {'L': deque[(x, y, frame_num)], 'R': deque[...]}
        self.history: dict = {}

    def update(self, wrists_per_person: list, processed_frame_num: int) -> None:
        for tid, wrist_dict in wrists_per_person:
            slot = self.history.setdefault(tid, {})
            for label, (x, y) in wrist_dict.items():
                dq = slot.setdefault(label, deque(maxlen=self.history_frames))
                dq.append((x, y, processed_frame_num))

    def get_velocity(self, track_id: int, label: str) -> tuple:
        """Returns (vx, vy) in pixels per processed frame, or None if unknown."""
        slot = self.history.get(track_id, {})
        dq = slot.get(label)
        if dq is None or len(dq) < 2:
            return None
        x0, y0, f0 = dq[0]
        x1, y1, f1 = dq[-1]
        dframes = f1 - f0
        if dframes == 0:
            return None
        return ((x1 - x0) / dframes, (y1 - y0) / dframes)

    def speed(self, track_id: int, label: str) -> float:
        v = self.get_velocity(track_id, label)
        if v is None:
            return 0.0
        return math.hypot(v[0], v[1])

    def is_moving_toward(self, track_id: int, label: str, target_xy: tuple,
                         min_dot: float = 0.0) -> bool:
        """
        True if the wrist's recent velocity vector points within ±90° of the
        direction to target (positive dot product).
        """
        v = self.get_velocity(track_id, label)
        if v is None:
            return False
        slot = self.history.get(track_id, {})
        dq = slot.get(label)
        if not dq:
            return False
        wx, wy, _ = dq[-1]
        tx, ty = target_xy
        dx, dy = tx - wx, ty - wy
        dot = v[0] * dx + v[1] * dy
        return dot > min_dot

    def summary_for_alert(self, track_id: int, target_xy: tuple = None) -> dict:
        """Return motion stats useful for inclusion in an alert payload."""
        out = {}
        for label in ("L", "R"):
            v = self.get_velocity(track_id, label)
            if v is None:
                continue
            entry = {"speed_px_per_frame": math.hypot(v[0], v[1])}
            if target_xy is not None:
                entry["moving_toward_target"] = self.is_moving_toward(track_id, label, target_xy)
            out[label] = entry
        return out

    def drop_stale(self, active_track_ids: set) -> None:
        for tid in [t for t in self.history if t not in active_track_ids]:
            del self.history[tid]

    def reset(self) -> None:
        self.history.clear()
