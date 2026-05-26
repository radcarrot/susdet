class WristSmoother:
    """
    Per-track EMA smoothing for wrist keypoints.

    Keeps wrist coordinates stable across frames so the wrist-in-bag check
    doesn't flicker when YOLO pose jitters by a few pixels each frame.

    Smoothed_t = alpha * raw_t + (1 - alpha) * Smoothed_{t-1}
      alpha = 1.0 -> no smoothing (use raw)
      alpha = 0.0 -> never update (frozen)
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.prev: dict = {}  # track_id -> {'L': (x,y), 'R': (x,y)}

    def smooth(self, wrists_per_person: list) -> list:
        """
        wrists_per_person: [(track_id, {'L': (x,y), 'R': (x,y)}), ...]
        Returns same shape with EMA-smoothed coords.
        """
        out = []
        for tid, w_dict in wrists_per_person:
            prev = self.prev.get(tid, {})
            smoothed = {}
            for key, (x, y) in w_dict.items():
                if key in prev:
                    px, py = prev[key]
                    sx = self.alpha * x + (1 - self.alpha) * px
                    sy = self.alpha * y + (1 - self.alpha) * py
                    smoothed[key] = (sx, sy)
                else:
                    smoothed[key] = (x, y)
            self.prev[tid] = smoothed
            out.append((tid, smoothed))
        return out

    def reset(self) -> None:
        """Clear smoothing history (call between videos)."""
        self.prev.clear()

    def drop_stale(self, active_track_ids: set) -> None:
        """Remove smoothing history for tracks no longer visible."""
        stale = [tid for tid in self.prev if tid not in active_track_ids]
        for tid in stale:
            del self.prev[tid]
