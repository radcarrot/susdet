import numpy as np

from detector.behavior_features import (
    FEATURE_NAMES,
    BehaviorFeatureExtractor,
    RollingSequenceBuffer,
    SequenceExporter,
)
from detector.disappearance import ItemDisappearanceTracker
from detector.loitering import PersonTracker
from detector.motion import WristMotionTracker


def test_feature_extraction_and_export(tmp_path):
    effective_fps = 10.0
    person_tracker = PersonTracker(threshold_seconds=5.0, effective_fps=effective_fps)
    motion_tracker = WristMotionTracker(history_seconds=2.0, effective_fps=effective_fps)
    disappearance_tracker = ItemDisappearanceTracker(
        missing_threshold_seconds=0.1,
        min_stable_seconds=0.1,
        effective_fps=effective_fps,
        proximity_radius_px=200.0,
    )
    extractor = BehaviorFeatureExtractor(
        effective_fps=effective_fps,
        bag_padding_px=10,
        recent_disappearance_seconds=2.0,
    )
    buffer_manager = RollingSequenceBuffer(sequence_length=3)
    exporter = SequenceExporter(
        output_dir=str(tmp_path),
        sequence_length=3,
        stride=1,
        label="suspicious",
    )

    frame_shape = (100, 200, 3)
    persons = [(7, np.array([10, 10, 70, 90], dtype=float))]
    bags = [(3, np.array([48, 35, 85, 92], dtype=float))]
    visible_ids = {7}

    for frame_num in range(1, 4):
        person_tracker.update(visible_ids)
        wrists = [(7, {"L": (50.0 + frame_num, 60.0), "R": (58.0 + frame_num, 62.0)})]
        motion_tracker.update(wrists, frame_num)
        disappearance_tracker.update(
            items_visible=[(10, np.array([40, 40, 48, 60], dtype=float))],
            wrists_per_person=wrists,
            processed_frame_num=frame_num,
        )
        rows = extractor.build_frame_features(
            frame_shape=frame_shape,
            processed_frame_num=frame_num,
            persons=persons,
            bags=bags,
            wrists_per_person=wrists,
            person_tracker=person_tracker,
            motion_tracker=motion_tracker,
            shelf_tracker=None,
            disappearance_tracker=disappearance_tracker,
            active_concealment_pairs={(7, 3)},
        )
        buffer_manager.append(rows)

    disappearance_tracker.update(items_visible=[], wrists_per_person=wrists, processed_frame_num=4)
    disappearance_tracker.update(items_visible=[], wrists_per_person=wrists, processed_frame_num=5)

    rows = extractor.build_frame_features(
        frame_shape=frame_shape,
        processed_frame_num=5,
        persons=persons,
        bags=bags,
        wrists_per_person=wrists,
        person_tracker=person_tracker,
        motion_tracker=motion_tracker,
        shelf_tracker=None,
        disappearance_tracker=disappearance_tracker,
        active_concealment_pairs={(7, 3)},
    )
    updated = buffer_manager.append(rows)
    exported = exporter.export_ready(
        buffer_manager=buffer_manager,
        updated_track_ids=updated,
        video_label="sl1.mp4",
        source_id="input/sl1.mp4",
    )

    assert exported == 1
    assert len(FEATURE_NAMES) == rows[0]["features"].shape[0]

    feature_map = dict(zip(FEATURE_NAMES, rows[0]["features"].tolist()))
    assert feature_map["bag_interaction_flag"] == 1.0
    assert feature_map["wrist_in_bag_ratio"] > 0.0
    assert feature_map["recent_disappearance_flag"] == 1.0
    assert feature_map["active_concealment_flag"] == 1.0
    assert feature_map["dwell_seconds"] > 0.0

    exported_files = list(tmp_path.glob("*.npz"))
    assert len(exported_files) == 1
    payload = np.load(exported_files[0], allow_pickle=False)
    assert payload["features"].shape == (3, len(FEATURE_NAMES))
    assert payload["label"].item() == "suspicious"
