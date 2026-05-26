import math
import cv2
import numpy as np
from typing import Optional


class WristState:
    __slots__ = ["state", "in_shelf_frames", "tracking_frames", "active_shelf_idx", "label"]

    def __init__(self):
        self.state = "IDLE"
        self.in_shelf_frames = 0
        self.tracking_frames = 0
        self.active_shelf_idx: Optional[int] = None
        self.label = "IDLE"


class PersonState:
    __slots__ = ["left", "right", "last_suspicious_frame", "last_suspicious_shelf_idx"]

    def __init__(self):
        self.left = WristState()
        self.right = WristState()
        self.last_suspicious_frame = -9999
        self.last_suspicious_shelf_idx = None


class ShelfROITracker:
    """
    Trajectory-based shelf interaction detector.

    Tracks wrist destination after shelf exit:
      Returns to shelf  -> INSPECTION (benign, product browsing)
      Reaches torso/pocket zone -> SUSPICIOUS (potential concealment)
      Timeout -> inconclusive, reset
    """

    def __init__(
        self,
        shelf_polygons: list,
        min_dwell_seconds: float,
        pickup_memory_seconds: float,
        effective_fps: float,
        tracking_timeout_seconds: float = 3.0,
        torso_radius_px: float = 120.0,
        pocket_extra_radius_px: float = 60.0,
    ):
        self.shelves = [np.array(p, dtype=np.int32) for p in shelf_polygons]
        self.effective_fps = effective_fps
        self.pickup_memory_frames = max(1, int(pickup_memory_seconds * effective_fps))
        self.min_dwell_frames = max(1, int(min_dwell_seconds * effective_fps))
        self.tracking_timeout_frames = max(5, int(tracking_timeout_seconds * effective_fps))
        self.torso_radius_px = torso_radius_px
        self.pocket_extra_radius_px = pocket_extra_radius_px
        self.persons: dict = {}

    def update(
        self,
        wrists_per_person: list,
        processed_frame_num: int,
        body_kp_per_person: list = None,
    ) -> list:
        """
        wrists_per_person:  [(person_id, {'L': (x,y), 'R': (x,y)}), ...]
        body_kp_per_person: [(person_id, {'torso_cx': f, 'torso_cy': f, 'hip_y': f}), ...]
        Returns alerts: [{event_type, person_id, shelf_idx, frame_num}, ...]
          event_type: 'SUSPICIOUS' | 'INSPECTION'
        """
        kp_map = {tid: kp for tid, kp in body_kp_per_person} if body_kp_per_person else {}
        alerts = []

        for tid, wrist_dict in wrists_per_person:
            if tid not in self.persons:
                self.persons[tid] = PersonState()
            ps = self.persons[tid]
            kp = kp_map.get(tid, {})

            for wrist_key, side_attr in [("L", "left"), ("R", "right")]:
                pt = wrist_dict.get(wrist_key)
                if pt is None:
                    continue
                ws = getattr(ps, side_attr)
                prev_shelf_idx = ws.active_shelf_idx
                ws, outcome = self._tick(ws, pt, kp)
                setattr(ps, side_attr, ws)

                if outcome == "SUSPICIOUS":
                    ps.last_suspicious_frame = processed_frame_num
                    ps.last_suspicious_shelf_idx = prev_shelf_idx
                    alerts.append({
                        "event_type": "SUSPICIOUS",
                        "person_id": tid,
                        "shelf_idx": prev_shelf_idx,
                        "frame_num": processed_frame_num,
                    })
                elif outcome == "INSPECTION":
                    alerts.append({
                        "event_type": "INSPECTION",
                        "person_id": tid,
                        "shelf_idx": prev_shelf_idx,
                        "frame_num": processed_frame_num,
                    })

        return alerts

    def _tick(self, ws: WristState, pt: tuple, kp: dict):
        outcome = None
        inside, shelf_idx = self._point_in_any_shelf(pt)

        if ws.state == "IDLE":
            if inside:
                ws.in_shelf_frames += 1
                ws.active_shelf_idx = shelf_idx
                if ws.in_shelf_frames >= self.min_dwell_frames:
                    ws.state = "IN_SHELF"
                    ws.label = "IN_SHELF"
            else:
                ws.in_shelf_frames = 0

        elif ws.state == "IN_SHELF":
            if inside:
                ws.in_shelf_frames += 1
            else:
                ws.state = "TRACKING"
                ws.tracking_frames = 0
                ws.label = "TRACKING"

        elif ws.state == "TRACKING":
            ws.tracking_frames += 1
            if inside:
                outcome = "INSPECTION"
                ws = _reset_wrist()
            elif self._in_body_zone(pt, kp):
                outcome = "SUSPICIOUS"
                ws = _reset_wrist()
            elif ws.tracking_frames > self.tracking_timeout_frames:
                ws = _reset_wrist()

        return ws, outcome

    def _in_body_zone(self, pt: tuple, kp: dict) -> bool:
        torso_cx = kp.get("torso_cx")
        torso_cy = kp.get("torso_cy")
        if torso_cx is None or torso_cy is None:
            return False

        if math.hypot(pt[0] - torso_cx, pt[1] - torso_cy) <= self.torso_radius_px:
            return True

        hip_y = kp.get("hip_y")
        if hip_y is not None and pt[1] > hip_y:
            pocket_dist = math.hypot(pt[0] - torso_cx, pt[1] - hip_y)
            if pocket_dist <= (self.torso_radius_px + self.pocket_extra_radius_px):
                return True

        return False

    def _point_in_any_shelf(self, pt: tuple) -> tuple:
        for idx, shelf in enumerate(self.shelves):
            if cv2.pointPolygonTest(shelf, (float(pt[0]), float(pt[1])), False) >= 0:
                return True, idx
        return False, None

    def had_recent_pickup(self, person_id: int, processed_frame_num: int) -> dict:
        """API compat: returns most recent SUSPICIOUS event within memory window."""
        ps = self.persons.get(person_id)
        if ps is None:
            return None
        gap = processed_frame_num - ps.last_suspicious_frame
        if gap <= self.pickup_memory_frames:
            return {
                "shelf_idx": ps.last_suspicious_shelf_idx,
                "last_pickup_frame": ps.last_suspicious_frame,
                "frames_ago": gap,
                "seconds_ago": gap / self.effective_fps,
            }
        return None

    def get_alert_persons(self, processed_frame_num: int, recent_frames: int = 0) -> set:
        """Person IDs currently in TRACKING state or recently SUSPICIOUS."""
        result = set()
        for tid, ps in self.persons.items():
            if ps.left.state == "TRACKING" or ps.right.state == "TRACKING":
                result.add(tid)
            if (processed_frame_num - ps.last_suspicious_frame) <= recent_frames:
                result.add(tid)
        return result

    def get_active_shelf_pairs(self) -> set:
        result = set()
        for tid, ps in self.persons.items():
            for ws in (ps.left, ps.right):
                if ws.state == "IN_SHELF" and ws.active_shelf_idx is not None:
                    result.add((tid, ws.active_shelf_idx))
        return result

    def drop_stale_persons(self, active_track_ids: set) -> None:
        for tid in list(self.persons.keys()):
            if tid not in active_track_ids:
                del self.persons[tid]

    def reset(self) -> None:
        self.persons.clear()


def _reset_wrist() -> WristState:
    return WristState()
