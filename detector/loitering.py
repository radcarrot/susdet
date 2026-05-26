import math
from dataclasses import dataclass


@dataclass
class PersonState:
    track_id: int
    total_dwell_frames: int = 0
    last_seen_processed: int = 0
    loitering_alerted: bool = False


class PersonTracker:
    def __init__(self, threshold_seconds: float, effective_fps: float):
        self.threshold_frames = math.ceil(threshold_seconds * effective_fps)
        self.effective_fps = effective_fps
        self.persons: dict[int, PersonState] = {}
        self.processed_count: int = 0

    def update(self, active_track_ids: set) -> list:
        """
        Call once per processed frame with the set of visible person track IDs.
        Returns list of (track_id, dwell_seconds) for IDs that just crossed threshold.
        """
        self.processed_count += 1
        newly_alerted = []

        for tid in active_track_ids:
            if tid not in self.persons:
                self.persons[tid] = PersonState(track_id=tid)
            state = self.persons[tid]
            state.total_dwell_frames += 1
            state.last_seen_processed = self.processed_count

            if (
                not state.loitering_alerted
                and state.total_dwell_frames >= self.threshold_frames
            ):
                state.loitering_alerted = True
                dwell_sec = state.total_dwell_frames / self.effective_fps
                newly_alerted.append((tid, dwell_sec))

        return newly_alerted

    def remove_stale(self, max_gap_frames: int = 30) -> set:
        """Remove persons not seen recently. Returns set of removed track IDs."""
        stale = {
            tid
            for tid, s in self.persons.items()
            if (self.processed_count - s.last_seen_processed) > max_gap_frames
        }
        for tid in stale:
            del self.persons[tid]
        return stale

    def get_dwell_seconds(self, track_id: int) -> float:
        state = self.persons.get(track_id)
        if state is None:
            return 0.0
        return state.total_dwell_frames / self.effective_fps
