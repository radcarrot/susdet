import math


class ItemDisappearanceTracker:
    """
    Watches shelf items (bottle, cell phone, book, etc.).
    Flags items that were stably visible for a minimum time and then vanish.

    A disappearance correlated with a wrist nearby is a strong theft signal —
    even when bag detection or wrist-in-bag fails.

    State per item track_id:
      first_seen_frame, last_seen_frame, last_bbox, stable_frames
    """

    def __init__(
        self,
        missing_threshold_seconds: float,
        min_stable_seconds: float,
        effective_fps: float,
        proximity_radius_px: float = 150.0,
    ):
        self.missing_threshold_frames = max(1, int(missing_threshold_seconds * effective_fps))
        self.min_stable_frames = max(1, int(min_stable_seconds * effective_fps))
        self.proximity_radius_px = proximity_radius_px
        self.effective_fps = effective_fps
        self.items: dict = {}     # tid -> state dict

    def update(
        self,
        items_visible: list,        # [(track_id, xyxy), ...]
        wrists_per_person: list,    # [(person_id, {'L': (x,y), 'R': (x,y)}), ...]
        processed_frame_num: int,
    ) -> list:
        """
        Returns list of disappearance alerts that fired this frame.
        Each alert: {item_id, last_bbox, frames_missing, near_person_id_or_none}
        """
        seen_now = set()
        for tid, box in items_visible:
            seen_now.add(tid)
            if tid not in self.items:
                self.items[tid] = {
                    "first": processed_frame_num,
                    "last": processed_frame_num,
                    "bbox": box,
                    "reported": False,
                    "reported_frame": None,
                    "near_person_id": None,
                }
            else:
                self.items[tid]["last"] = processed_frame_num
                self.items[tid]["bbox"] = box

        alerts = []
        for tid, info in list(self.items.items()):
            if tid in seen_now or info["reported"]:
                continue
            gap = processed_frame_num - info["last"]
            stable = info["last"] - info["first"]
            if gap >= self.missing_threshold_frames and stable >= self.min_stable_frames:
                near = self._nearest_wrist_person(info["bbox"], wrists_per_person)
                alerts.append({
                    "item_id": tid,
                    "last_bbox": info["bbox"].tolist() if hasattr(info["bbox"], "tolist") else list(info["bbox"]),
                    "frames_missing": gap,
                    "seconds_missing": gap / self.effective_fps,
                    "near_person_id": near,
                })
                info["reported"] = True
                info["reported_frame"] = processed_frame_num
                info["near_person_id"] = near
        return alerts

    def _nearest_wrist_person(self, item_bbox, wrists_per_person) -> int:
        """
        If any wrist was within proximity_radius_px of the item's last centroid,
        return that person's track_id. Otherwise None.
        """
        cx = (item_bbox[0] + item_bbox[2]) / 2.0
        cy = (item_bbox[1] + item_bbox[3]) / 2.0
        best_tid, best_dist = None, self.proximity_radius_px
        for tid, w_dict in wrists_per_person:
            for (wx, wy) in w_dict.values():
                d = math.hypot(wx - cx, wy - cy)
                if d <= best_dist:
                    best_dist = d
                    best_tid = tid
        return best_tid

    def get_recent_disappearances(self, within_processed_frames: int,
                                  current_frame: int) -> list:
        """For correlating with concealment alerts: items that disappeared recently."""
        return [
            (tid, info)
            for tid, info in self.items.items()
            if info["reported"]
            and info.get("reported_frame") is not None
            and (current_frame - info["reported_frame"]) <= within_processed_frames
        ]

    def reset(self) -> None:
        self.items.clear()
