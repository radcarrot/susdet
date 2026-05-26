from collections import deque
from pathlib import Path
import re

import cv2
import numpy as np


FEATURE_NAMES = [
    "person_cx",
    "person_cy",
    "person_w",
    "person_h",
    "torso_vel_x",
    "torso_vel_y",
    "torso_speed",
    "dwell_seconds",
    "left_wrist_x",
    "left_wrist_y",
    "left_wrist_visible",
    "right_wrist_x",
    "right_wrist_y",
    "right_wrist_visible",
    "left_wrist_vel_x",
    "left_wrist_vel_y",
    "left_wrist_speed",
    "right_wrist_vel_x",
    "right_wrist_vel_y",
    "right_wrist_speed",
    "nearest_bag_distance",
    "bag_interaction_flag",
    "wrist_in_bag_ratio",
    "nearest_shelf_signed_distance",
    "shelf_inside_flag",
    "recent_pickup_flag",
    "recent_pickup_seconds",
    "recent_disappearance_flag",
    "recent_disappearance_seconds",
    "active_concealment_flag",
]


class BehaviorFeatureExtractor:
    """
    Builds interpretable per-person temporal features from the live pipeline.

    These vectors are designed to serve both offline GRU training and
    streaming inference, so the features stay close to the existing tracker
    outputs instead of introducing a separate CV stack.
    """

    def __init__(
        self,
        effective_fps: float,
        bag_padding_px: int = 0,
        torso_history_seconds: float = 2.0,
        recent_disappearance_seconds: float = 3.0,
    ):
        self.effective_fps = effective_fps
        self.bag_padding_px = bag_padding_px
        self.recent_disappearance_frames = max(
            1, int(recent_disappearance_seconds * effective_fps)
        )
        self.torso_history_frames = max(2, int(torso_history_seconds * effective_fps))
        self._box_history: dict[int, deque] = {}

    def build_frame_features(
        self,
        frame_shape: tuple,
        processed_frame_num: int,
        persons: list,
        bags: list,
        wrists_per_person: list,
        person_tracker=None,
        motion_tracker=None,
        shelf_tracker=None,
        disappearance_tracker=None,
        active_concealment_pairs=None,
    ) -> list:
        frame_h, frame_w = frame_shape[:2]
        diag = max(1.0, float(np.hypot(frame_w, frame_h)))
        wrist_map = {tid: wrist_dict for tid, wrist_dict in wrists_per_person}
        active_concealment_pairs = active_concealment_pairs or set()

        rows = []
        for tid, person_box in persons:
            self._update_box_history(tid, person_box, processed_frame_num)
            wrists = wrist_map.get(tid, {})
            box_features = self._person_box_features(person_box, frame_w, frame_h)
            torso_vel = self._torso_velocity_features(tid, frame_w, frame_h, diag)
            dwell_seconds = self._dwell_seconds(person_tracker, tid)
            wrist_features = self._wrist_features(tid, wrists, motion_tracker, frame_w, frame_h, diag)
            bag_features = self._bag_features(wrists, bags, diag)
            shelf_features = self._shelf_features(
                tid, wrists, shelf_tracker, processed_frame_num, diag
            )
            disappearance_features = self._disappearance_features(
                tid, disappearance_tracker, processed_frame_num
            )
            active_concealment = float(any(person_id == tid for person_id, _ in active_concealment_pairs))

            features = np.array(
                box_features
                + torso_vel
                + [dwell_seconds]
                + wrist_features
                + bag_features
                + shelf_features
                + disappearance_features
                + [active_concealment],
                dtype=np.float32,
            )

            rows.append(
                {
                    "track_id": tid,
                    "processed_frame_num": processed_frame_num,
                    "features": features,
                }
            )

        return rows

    def drop_stale(self, active_track_ids: set) -> None:
        for tid in list(self._box_history.keys()):
            if tid not in active_track_ids:
                del self._box_history[tid]

    @staticmethod
    def feature_names() -> list:
        return list(FEATURE_NAMES)

    def _update_box_history(self, tid: int, box: np.ndarray, processed_frame_num: int) -> None:
        cx, cy = self._box_center(box)
        history = self._box_history.setdefault(
            tid, deque(maxlen=self.torso_history_frames)
        )
        history.append((cx, cy, processed_frame_num))

    def _person_box_features(self, person_box: np.ndarray, frame_w: int, frame_h: int) -> list:
        x1, y1, x2, y2 = [float(v) for v in person_box[:4]]
        cx, cy = self._box_center(person_box)
        return [
            cx / max(1.0, frame_w),
            cy / max(1.0, frame_h),
            max(0.0, x2 - x1) / max(1.0, frame_w),
            max(0.0, y2 - y1) / max(1.0, frame_h),
        ]

    def _torso_velocity_features(self, tid: int, frame_w: int, frame_h: int, diag: float) -> list:
        history = self._box_history.get(tid)
        if history is None or len(history) < 2:
            return [0.0, 0.0, 0.0]

        x0, y0, f0 = history[0]
        x1, y1, f1 = history[-1]
        dframes = f1 - f0
        if dframes <= 0:
            return [0.0, 0.0, 0.0]

        vx_px = (x1 - x0) / dframes
        vy_px = (y1 - y0) / dframes
        vx = (vx_px * self.effective_fps) / max(1.0, frame_w)
        vy = (vy_px * self.effective_fps) / max(1.0, frame_h)
        speed = (float(np.hypot(vx_px, vy_px)) * self.effective_fps) / diag
        return [vx, vy, speed]

    def _dwell_seconds(self, person_tracker, tid: int) -> float:
        if person_tracker is None or not hasattr(person_tracker, "get_dwell_seconds"):
            return 0.0
        return float(person_tracker.get_dwell_seconds(tid))

    def _wrist_features(
        self,
        tid: int,
        wrists: dict,
        motion_tracker,
        frame_w: int,
        frame_h: int,
        diag: float,
    ) -> list:
        out = []
        for label in ("L", "R"):
            point = wrists.get(label)
            if point is None:
                out.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue

            wx, wy = point
            visible = 1.0
            vx = vy = speed = 0.0
            if motion_tracker is not None:
                velocity = motion_tracker.get_velocity(tid, label)
                if velocity is not None:
                    vx = (velocity[0] * self.effective_fps) / max(1.0, frame_w)
                    vy = (velocity[1] * self.effective_fps) / max(1.0, frame_h)
                    speed = (
                        float(np.hypot(velocity[0], velocity[1])) * self.effective_fps
                    ) / diag

            out.extend(
                [
                    wx / max(1.0, frame_w),
                    wy / max(1.0, frame_h),
                    visible,
                    vx,
                    vy,
                    speed,
                ]
            )
        return out

    def _bag_features(self, wrists: dict, bags: list, diag: float) -> list:
        points = list(wrists.values())
        if not points or not bags:
            return [1.0, 0.0, 0.0]

        padded_bags = [self._pad_box(box, self.bag_padding_px) for _, box in bags]
        min_distance = float("inf")
        inside_count = 0

        for point in points:
            point_inside_any = False
            for bag_box in padded_bags:
                min_distance = min(min_distance, self._point_to_box_distance(point, bag_box))
                if self._point_in_box(point, bag_box):
                    point_inside_any = True
            if point_inside_any:
                inside_count += 1

        distance_norm = min_distance / diag if min_distance != float("inf") else 1.0
        wrist_in_bag_ratio = inside_count / max(1, len(points))
        bag_interaction = float(wrist_in_bag_ratio > 0.0)
        return [distance_norm, bag_interaction, wrist_in_bag_ratio]

    def _shelf_features(
        self,
        tid: int,
        wrists: dict,
        shelf_tracker,
        processed_frame_num: int,
        diag: float,
    ) -> list:
        if shelf_tracker is None or not getattr(shelf_tracker, "shelves", None) or not wrists:
            return [0.0, 0.0, 0.0, 0.0]

        best_signed_distance = None
        inside_flag = 0.0
        for point in wrists.values():
            for shelf_poly in shelf_tracker.shelves:
                dist = cv2.pointPolygonTest(
                    shelf_poly, (float(point[0]), float(point[1])), True
                )
                if best_signed_distance is None or abs(dist) < abs(best_signed_distance):
                    best_signed_distance = dist
                if dist >= 0:
                    inside_flag = 1.0

        recent = shelf_tracker.had_recent_pickup(tid, processed_frame_num)
        recent_pickup_flag = 1.0 if recent is not None else 0.0
        recent_pickup_seconds = float(recent["seconds_ago"]) if recent is not None else 0.0
        signed_distance_norm = (
            float(best_signed_distance) / diag if best_signed_distance is not None else 0.0
        )
        return [signed_distance_norm, inside_flag, recent_pickup_flag, recent_pickup_seconds]

    def _disappearance_features(
        self, tid: int, disappearance_tracker, processed_frame_num: int
    ) -> list:
        if disappearance_tracker is None:
            return [0.0, 0.0]

        recent = disappearance_tracker.get_recent_disappearances(
            within_processed_frames=self.recent_disappearance_frames,
            current_frame=processed_frame_num,
        )
        matches = [
            record
            for _, record in recent
            if record.get("near_person_id") == tid and record.get("reported_frame") is not None
        ]
        if not matches:
            return [0.0, 0.0]

        seconds_ago = min(
            (processed_frame_num - record["reported_frame"]) / self.effective_fps
            for record in matches
        )
        return [1.0, float(seconds_ago)]

    @staticmethod
    def _box_center(box: np.ndarray) -> tuple:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @staticmethod
    def _pad_box(box: np.ndarray, pad: int) -> np.ndarray:
        out = np.array(box, dtype=float).copy()
        if pad:
            out[0] -= pad
            out[1] -= pad
            out[2] += pad
            out[3] += pad
        return out

    @staticmethod
    def _point_in_box(point: tuple, box: np.ndarray) -> bool:
        px, py = point
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        return x1 <= px <= x2 and y1 <= py <= y2

    @staticmethod
    def _point_to_box_distance(point: tuple, box: np.ndarray) -> float:
        px, py = [float(v) for v in point]
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        return float(np.hypot(dx, dy))


class RollingSequenceBuffer:
    def __init__(self, sequence_length: int):
        self.sequence_length = sequence_length
        self.buffers: dict[int, deque] = {}

    def append(self, feature_rows: list) -> list:
        updated_track_ids = []
        for row in feature_rows:
            tid = row["track_id"]
            buffer_ = self.buffers.setdefault(tid, deque(maxlen=self.sequence_length))
            buffer_.append(row)
            updated_track_ids.append(tid)
        return updated_track_ids

    def drop_stale(self, active_track_ids: set) -> None:
        for tid in list(self.buffers.keys()):
            if tid not in active_track_ids:
                del self.buffers[tid]

    def get_sequence(self, track_id: int) -> np.ndarray | None:
        buffer_ = self.buffers.get(track_id)
        if buffer_ is None or len(buffer_) < self.sequence_length:
            return None
        return np.stack([row["features"] for row in buffer_], axis=0).astype(np.float32)

    def get_frame_span(self, track_id: int) -> tuple | None:
        buffer_ = self.buffers.get(track_id)
        if buffer_ is None or len(buffer_) < self.sequence_length:
            return None
        return buffer_[0]["processed_frame_num"], buffer_[-1]["processed_frame_num"]


class SequenceExporter:
    def __init__(self, output_dir: str, sequence_length: int, stride: int, label: str = "unlabeled"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sequence_length = sequence_length
        self.stride = max(1, stride)
        self.label = label
        self._last_export_end: dict[tuple, int] = {}

    def export_ready(
        self,
        buffer_manager: RollingSequenceBuffer,
        updated_track_ids: list,
        video_label: str,
        source_id: str,
    ) -> int:
        exported = 0
        safe_video = self._sanitize(video_label)
        safe_source = str(source_id)

        for tid in updated_track_ids:
            sequence = buffer_manager.get_sequence(tid)
            span = buffer_manager.get_frame_span(tid)
            if sequence is None or span is None:
                continue

            frame_start, frame_end = span
            key = (video_label, tid)
            last_end = self._last_export_end.get(key)
            if last_end is not None and (frame_end - last_end) < self.stride:
                continue

            filename = f"{safe_video}_track{tid}_f{frame_start:06d}_{frame_end:06d}.npz"
            out_path = self.output_dir / filename
            np.savez_compressed(
                out_path,
                features=sequence,
                feature_names=np.array(FEATURE_NAMES, dtype="<U64"),
                track_id=np.int32(tid),
                video_label=np.array(video_label),
                source_id=np.array(safe_source),
                frame_start=np.int32(frame_start),
                frame_end=np.int32(frame_end),
                label=np.array(self.label),
            )
            self._last_export_end[key] = frame_end
            exported += 1

        return exported

    @staticmethod
    def _sanitize(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
