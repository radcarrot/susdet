import math
import time
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class TripwireState:
    continuous_overlap_frames: int = 0
    vlm_last_fired_time: Optional[float] = None
    alert_active: bool = False
    pending_future: Optional[Future] = None
    pending_meta: dict = field(default_factory=dict)


class ConcealmentDetector:
    """
    Pose-based concealment tripwire.
    Fires when a person's wrist keypoint stays inside a bag bounding box
    for > overlap_threshold_seconds continuous time.

    Catches concealment of ANY object (clothing, packaged goods, items not in
    COCO classes) since it detects the gesture, not the item.
    """

    def __init__(
        self,
        overlap_threshold_seconds: float,
        vlm_cooldown_seconds: float,
        effective_fps: float,
        vlm_client,
        containment_threshold: float = 0.3,  # legacy; unused in pose mode
        bag_padding_px: int = 0,
    ):
        self.overlap_threshold_frames = math.ceil(overlap_threshold_seconds * effective_fps)
        self.vlm_cooldown_seconds = vlm_cooldown_seconds
        self.effective_fps = effective_fps
        self.vlm_client = vlm_client
        self.bag_padding_px = bag_padding_px
        self.tripwires: dict = {}  # key: (person_id, bag_id)
        self._executor = ThreadPoolExecutor(max_workers=2)

    def update(
        self,
        wrists_per_person: list,   # [(person_id, {'L': (x,y), 'R': (x,y)}), ...]
        bag_boxes: list,           # [(bag_id, xyxy_np_array), ...]
        buffer_frames: list,
    ) -> list:
        """
        Returns list of alert dicts for completed VLM calls this frame.
        VLM calls are dispatched asynchronously — results appear on a future frame.
        """
        alerts = self._collect_completed_futures()
        active_pairs = set()

        # pre-pad bag boxes once per call
        padded_bags = [(bid, self._pad_box(b, self.bag_padding_px)) for bid, b in bag_boxes]

        for person_id, wrist_dict in wrists_per_person:
            for bag_id, padded_box in padded_bags:
                pair = (person_id, bag_id)
                active_pairs.add(pair)

                if pair not in self.tripwires:
                    self.tripwires[pair] = TripwireState()

                state = self.tripwires[pair]
                wrist_inside = any(self._point_in_box(p, padded_box) for p in wrist_dict.values())

                if wrist_inside:
                    state.continuous_overlap_frames += 1
                    state.alert_active = True

                    if (
                        state.continuous_overlap_frames > self.overlap_threshold_frames
                        and self._cooldown_elapsed(state)
                        and state.pending_future is None
                    ):
                        state.vlm_last_fired_time = time.time()
                        state.continuous_overlap_frames = 0
                        frames_snapshot = list(buffer_frames)
                        future = self._executor.submit(
                            self.vlm_client.verify_concealment, frames_snapshot
                        )
                        state.pending_future = future
                        state.pending_meta = {"person_id": person_id, "bag_id": bag_id}
                else:
                    state.continuous_overlap_frames = 0
                    state.alert_active = False

        # Keep state alive during cooldown period so it survives brief track loss
        now = time.time()
        for pair in list(self.tripwires.keys()):
            if pair not in active_pairs:
                s = self.tripwires[pair]
                cooldown_expired = (
                    s.vlm_last_fired_time is None
                    or (now - s.vlm_last_fired_time) >= self.vlm_cooldown_seconds
                )
                if cooldown_expired and s.pending_future is None:
                    del self.tripwires[pair]

        return alerts

    def _collect_completed_futures(self) -> list:
        alerts = []
        for state in self.tripwires.values():
            if state.pending_future is not None and state.pending_future.done():
                try:
                    vlm_result = state.pending_future.result()
                    meta = state.pending_meta
                    alerts.append({
                        "person_id": meta.get("person_id"),
                        "bag_id": meta.get("bag_id"),
                        "vlm_response": vlm_result,
                        "timestamp": time.time(),
                    })
                except Exception as e:
                    alerts.append({
                        "person_id": None,
                        "bag_id": None,
                        "vlm_response": {"error": str(e), "theft_confirmed": False},
                        "timestamp": time.time(),
                    })
                finally:
                    state.pending_future = None
                    state.pending_meta = {}
        return alerts

    def get_active_pairs(self) -> set:
        return {pair for pair, s in self.tripwires.items() if s.alert_active}

    def shutdown(self):
        self._executor.shutdown(wait=False)

    def _cooldown_elapsed(self, state: TripwireState) -> bool:
        if state.vlm_last_fired_time is None:
            return True
        return (time.time() - state.vlm_last_fired_time) >= self.vlm_cooldown_seconds

    @staticmethod
    def _pad_box(box: np.ndarray, pad: int) -> np.ndarray:
        """Expand xyxy box uniformly by `pad` pixels in all four directions."""
        if pad == 0:
            return box
        out = np.array(box, dtype=float).copy()
        out[0] -= pad
        out[1] -= pad
        out[2] += pad
        out[3] += pad
        return out

    @staticmethod
    def _point_in_box(point, box: np.ndarray) -> bool:
        """Returns True if (px, py) is inside the xyxy box."""
        if point is None or len(box) < 4:
            return False
        px, py = point[0], point[1]
        x1, y1, x2, y2 = box[:4]
        return x1 <= px <= x2 and y1 <= py <= y2
