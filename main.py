import argparse
import time
import yaml
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

from detector.video_engine import VideoEngine
from detector.loitering import PersonTracker
from detector.concealment import ConcealmentDetector
from detector.smoothing import WristSmoother
from detector.motion import WristMotionTracker
from detector.disappearance import ItemDisappearanceTracker
from detector.shelf import ShelfROITracker
from detector.behavior_features import (
    BehaviorFeatureExtractor,
    RollingSequenceBuffer,
    SequenceExporter,
)
from vlm.client import VLMClient
from alerts.dispatcher import print_alert, dispatch_webhook

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

BAG_CLASSES = {"backpack", "handbag", "suitcase"}
ITEM_CLASSES = {
    "bottle", "cell phone", "cup", "wine glass", "book", "laptop",
    "mouse", "remote", "keyboard", "banana", "apple", "orange",
    "sandwich", "donut", "cake", "scissors", "toothbrush",
}

# COCO pose keypoint indices
LEFT_SHOULDER_IDX = 5
RIGHT_SHOULDER_IDX = 6
LEFT_WRIST_IDX = 9
RIGHT_WRIST_IDX = 10
LEFT_HIP_IDX = 11
RIGHT_HIP_IDX = 12

COLOR_PERSON = (0, 200, 0)
COLOR_BAG = (200, 150, 0)
COLOR_WRIST = (0, 200, 200)
COLOR_ALERT = (0, 0, 255)
COLOR_CONCEALMENT = (200, 0, 200)
COLOR_SUSPICIOUS = (180, 50, 255)


def _check_key() -> str:
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        return "q"
    if key == ord("n"):
        return "n"
    return ""


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_sources(source) -> list:
    """
    Returns list of video sources to process.
    - int / "0": webcam, returns [0]
    - file path: returns [path]
    - directory: returns sorted list of video files found inside
    """
    try:
        return [int(source)]
    except (TypeError, ValueError):
        pass

    p = Path(source)
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not files:
            raise FileNotFoundError(f"No video files found in '{source}'. "
                                    f"Supported: {VIDEO_EXTENSIONS}")
        return [str(f) for f in files]

    if p.is_file():
        return [str(p)]

    raise FileNotFoundError(f"Source not found: '{source}'")


def parse_detections(results, model_names: dict) -> tuple:
    """Returns (persons, bags, items) — each as [(track_id, xyxy_np), ...]."""
    persons, bags, items = [], [], []
    if results is None or len(results) == 0:
        return persons, bags, items
    result = results[0]
    if result.boxes is None or result.boxes.id is None:
        return persons, bags, items

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    track_ids = result.boxes.id.cpu().numpy().astype(int)
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    for xyxy, tid, cid in zip(boxes_xyxy, track_ids, class_ids):
        name = model_names.get(cid, "")
        if name == "person":
            persons.append((int(tid), xyxy))
        elif name in BAG_CLASSES:
            bags.append((int(tid), xyxy))
        elif name in ITEM_CLASSES:
            items.append((int(tid), xyxy))
    return persons, bags, items


def extract_wrists_cropped(pose_model, frame, persons, kp_conf: float, padding_px: int,
                           device: str) -> tuple:
    """
    Per-person crop -> pose inference -> keypoints remapped to frame space.
    Returns (wrists_per_person, body_kp_per_person):
      wrists_per_person:  [(person_id, {'L': (x,y), 'R': (x,y)}), ...]
      body_kp_per_person: [(person_id, {'torso_cx': f, 'torso_cy': f, 'hip_y': f}), ...]
    """
    if not persons:
        return [], []

    h, w = frame.shape[:2]
    crops, offsets, ids = [], [], []
    for tid, box in persons:
        x1, y1, x2, y2 = box.astype(int)
        x1p = max(0, x1 - padding_px)
        y1p = max(0, y1 - padding_px)
        x2p = min(w, x2 + padding_px)
        y2p = min(h, y2 + padding_px)
        if x2p <= x1p or y2p <= y1p:
            continue
        crop = frame[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            continue
        crops.append(crop)
        offsets.append((x1p, y1p))
        ids.append(tid)

    if not crops:
        return [], []

    # batched inference on all crops at once
    results = pose_model.predict(crops, verbose=False, conf=0.1, device=device)

    wrists_out, body_kp_out = [], []
    for tid, (ox, oy), r in zip(ids, offsets, results):
        if r.keypoints is None or r.keypoints.xy is None:
            continue
        kpts_xy = r.keypoints.xy.cpu().numpy()
        if len(kpts_xy) == 0:
            continue
        kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None

        # crop should contain one primary person; take detection 0
        wrists = {}
        for label, idx in [("L", LEFT_WRIST_IDX), ("R", RIGHT_WRIST_IDX)]:
            x, y = kpts_xy[0, idx]
            conf = kpts_conf[0, idx] if kpts_conf is not None else 1.0
            if conf >= kp_conf and (x != 0 or y != 0):
                wrists[label] = (float(x + ox), float(y + oy))
        if wrists:
            wrists_out.append((tid, wrists))

        # torso keypoints: require >=1 shoulder AND >=1 hip for valid torso center
        shoulder_pts, hip_pts = [], []
        for idx in (LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX):
            x, y = kpts_xy[0, idx]
            conf = kpts_conf[0, idx] if kpts_conf is not None else 1.0
            if conf >= kp_conf and (x != 0 or y != 0):
                shoulder_pts.append((float(x + ox), float(y + oy)))
        for idx in (LEFT_HIP_IDX, RIGHT_HIP_IDX):
            x, y = kpts_xy[0, idx]
            conf = kpts_conf[0, idx] if kpts_conf is not None else 1.0
            if conf >= kp_conf and (x != 0 or y != 0):
                hip_pts.append((float(x + ox), float(y + oy)))
        if shoulder_pts and hip_pts:
            torso_pts = shoulder_pts + hip_pts
            kp: dict = {
                "torso_cx": sum(p[0] for p in torso_pts) / len(torso_pts),
                "torso_cy": sum(p[1] for p in torso_pts) / len(torso_pts),
                "hip_y": sum(p[1] for p in hip_pts) / len(hip_pts),
            }
            body_kp_out.append((tid, kp))

    return wrists_out, body_kp_out


def draw_annotations(frame, persons, bags, items, wrists_per_person,
                     loitering_ids, active_concealment_pairs,
                     motion_tracker=None, shelf_tracker=None, label="",
                     suspicious_person_ids=None):
    annotated = frame.copy()
    alert_person_ids = {p for p, _ in active_concealment_pairs}
    alert_bag_ids = {b for _, b in active_concealment_pairs}
    suspicious_person_ids = suspicious_person_ids or set()

    # shelf ROIs (drawn first so other annotations sit on top)
    if shelf_tracker is not None:
        active_pairs = shelf_tracker.get_active_shelf_pairs()
        for idx, poly in enumerate(shelf_tracker.shelves):
            occupied = any(s_idx == idx for _, s_idx in active_pairs)
            color = (0, 255, 255) if occupied else (40, 140, 200)  # bright yellow when wrist inside
            cv2.polylines(annotated, [poly], isClosed=True, color=color, thickness=2)
            cx, cy = poly.mean(axis=0).astype(int)
            cv2.putText(annotated, f"Shelf #{idx}", (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for tid, box in persons:
        x1, y1, x2, y2 = box.astype(int)
        if tid in loitering_ids:
            color, suffix = COLOR_ALERT, " [LOITERING]"
        elif tid in alert_person_ids:
            color, suffix = COLOR_CONCEALMENT, " [CONCEALING]"
        elif tid in suspicious_person_ids:
            color, suffix = COLOR_SUSPICIOUS, " [SUSPICIOUS]"
        else:
            color, suffix = COLOR_PERSON, ""
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"Person #{tid}{suffix}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    for tid, box in bags:
        x1, y1, x2, y2 = box.astype(int)
        color = COLOR_CONCEALMENT if tid in alert_bag_ids else COLOR_BAG
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"Bag #{tid}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for tid, box in items:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (180, 180, 180), 1)
        cv2.putText(annotated, f"Item #{tid}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    # draw wrist keypoints + motion arrows
    for tid, wrists in wrists_per_person:
        for label_key, (wx, wy) in wrists.items():
            cv2.circle(annotated, (int(wx), int(wy)), 6, COLOR_WRIST, -1)
            cv2.circle(annotated, (int(wx), int(wy)), 8, (0, 0, 0), 1)
            if motion_tracker is not None:
                v = motion_tracker.get_velocity(tid, label_key)
                if v is not None:
                    ex = int(wx + v[0] * 5)
                    ey = int(wy + v[1] * 5)
                    cv2.arrowedLine(annotated, (int(wx), int(wy)), (ex, ey),
                                    (255, 255, 0), 2, tipLength=0.3)

    status = f"Theft Detection PoC | {label} | Q=quit  N=next"
    cv2.putText(annotated, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return annotated


def _reset_yolo_tracker(model) -> None:
    """Reset each ultralytics tracker so track IDs don't bleed across videos."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    trackers = getattr(predictor, "trackers", None)
    if not trackers:
        return
    for t in trackers:
        if hasattr(t, "reset"):
            t.reset()


def _make_writer(source, cfg, cap) -> tuple:
    """Returns (writer, output_path) or (None, None) if output disabled."""
    out_cfg = cfg.get("output", {})
    if not out_cfg.get("enabled", False):
        return None, None

    out_dir = Path(out_cfg.get("dir", "output/"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(source, int):
        stem = f"webcam_{int(time.time())}"
    else:
        stem = Path(source).stem

    out_path = out_dir / f"{stem}_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*out_cfg.get("codec", "mp4v"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"[WARN] Could not open writer for {out_path}; output disabled for this video.")
        return None, None
    return writer, out_path


def process_video(
    source,
    cfg,
    det_model,
    pose_model,
    vlm,
    per_video_shelves=None,
    sequence_exporter=None,
    sequence_cfg=None,
) -> bool:
    """
    Run detection on one video source.
    Returns True to continue to next video, False to quit entirely.
    """
    label = str(source) if isinstance(source, int) else Path(source).name
    print(f"\n[INFO] Processing: {label}")
    _reset_yolo_tracker(det_model)
    _reset_yolo_tracker(pose_model)

    engine = VideoEngine(
        source=source,
        frame_skip=cfg["video"]["frame_skip"],
        buffer_seconds=cfg["video"].get("buffer_seconds", 5),
    )

    writer, out_path = _make_writer(source, cfg, engine.cap)
    if out_path:
        print(f"[INFO] Writing annotated output: {out_path}")

    person_tracker = PersonTracker(
        threshold_seconds=cfg["loitering"]["threshold_seconds"],
        effective_fps=engine.effective_fps,
    )

    concealment_detector = ConcealmentDetector(
        overlap_threshold_seconds=cfg["concealment"]["overlap_threshold_seconds"],
        vlm_cooldown_seconds=cfg["concealment"]["vlm_cooldown_seconds"],
        effective_fps=engine.effective_fps,
        vlm_client=vlm,
        containment_threshold=cfg["concealment"].get("containment_threshold", 0.3),
        bag_padding_px=cfg["concealment"].get("bag_padding_px", 0),
    )

    wrist_smoother = WristSmoother(alpha=cfg["concealment"].get("wrist_smoothing_alpha", 0.5))

    motion_tracker = WristMotionTracker(
        history_seconds=cfg["motion"].get("history_seconds", 2.0),
        effective_fps=engine.effective_fps,
    )
    disappearance_tracker = ItemDisappearanceTracker(
        missing_threshold_seconds=cfg["disappearance"].get("missing_threshold_seconds", 1.5),
        min_stable_seconds=cfg["disappearance"].get("min_stable_seconds", 0.5),
        effective_fps=engine.effective_fps,
        proximity_radius_px=cfg["disappearance"].get("proximity_radius_px", 150.0),
    )

    shelf_cfg = cfg.get("shelves", {})
    sequence_cfg = sequence_cfg or cfg.get("behavior_model", {})
    shelf_tracker = None
    behavior_extractor = None
    sequence_buffer = None

    if sequence_exporter is not None:
        behavior_extractor = BehaviorFeatureExtractor(
            effective_fps=engine.effective_fps,
            bag_padding_px=cfg["concealment"].get("bag_padding_px", 0),
            torso_history_seconds=cfg["motion"].get("history_seconds", 2.0),
            recent_disappearance_seconds=sequence_cfg.get(
                "recent_disappearance_seconds", 3.0
            ),
        )
        sequence_buffer = RollingSequenceBuffer(
            sequence_length=sequence_cfg.get("sequence_length", 60)
        )
        print(
            f"[INFO] Sequence export: ON ({sequence_cfg.get('sequence_length', 60)} frames -> "
            f"{sequence_exporter.output_dir})"
        )

    # Resolve ROIs for this specific video:
    #   - shelves.yaml has filename + polygons  -> use them
    #   - shelves.yaml has filename + null      -> explicit "no ROI" (moving cam)
    #   - filename absent from shelves.yaml     -> fall back to global config rois
    #   - webcam source                         -> fall back to global config rois
    video_rois = None
    if isinstance(source, str) and per_video_shelves:
        key = Path(source).name
        if key in per_video_shelves:
            video_rois = per_video_shelves[key]   # may be None (explicit skip)
        else:
            video_rois = shelf_cfg.get("rois") or None
    else:
        video_rois = shelf_cfg.get("rois") or None

    if shelf_cfg.get("enabled", True) and video_rois:
        shelf_tracker = ShelfROITracker(
            shelf_polygons=video_rois,
            min_dwell_seconds=shelf_cfg.get("min_dwell_seconds", 0.2),
            pickup_memory_seconds=shelf_cfg.get("pickup_memory_seconds", 8.0),
            effective_fps=engine.effective_fps,
            tracking_timeout_seconds=shelf_cfg.get("tracking_timeout_seconds", 3.0),
            torso_radius_px=shelf_cfg.get("torso_radius_px", 120.0),
            pocket_extra_radius_px=shelf_cfg.get("pocket_extra_radius_px", 60.0),
        )
        print(f"[INFO] Shelf ROI tracking: {len(video_rois)} polygon(s) for {label}")
    else:
        print(f"[INFO] Shelf ROI tracking: OFF for {label} (no ROIs / disabled)")

    processed_frame_num = 0

    annotated = None
    loitering_ids: set = set()
    active_concealment_pairs: set = set()
    keep_going = True

    while True:
        ok, frame, should_process = engine.read_frame()
        if not ok:
            print(f"[INFO] Finished: {label}")
            break

        if not should_process:
            # write last annotated frame (or raw if nothing annotated yet) to keep output continuous
            out_frame = annotated if annotated is not None else frame
            if writer is not None:
                writer.write(out_frame)
            cv2.imshow("Theft Detection PoC", out_frame)
            k = _check_key()
            if k == "q":
                keep_going = False
                break
            if k == "n":
                break
            continue

        det_results = det_model.track(
            frame,
            persist=True,
            tracker=cfg["detection"]["tracker"],
            device=cfg["detection"]["device"],
            conf=cfg["detection"]["confidence"],
            verbose=False,
        )
        persons, bags, items = parse_detections(det_results, det_model.names)
        processed_frame_num += 1

        wrists_per_person, body_kp_per_person = extract_wrists_cropped(
            pose_model, frame, persons,
            kp_conf=cfg["detection"].get("pose_kp_confidence", 0.1),
            padding_px=cfg["detection"].get("pose_crop_padding_px", 15),
            device=cfg["detection"]["device"],
        )
        wrists_per_person = wrist_smoother.smooth(wrists_per_person)
        active_person_ids = {tid for tid, _ in persons}
        wrist_smoother.drop_stale(active_person_ids)

        motion_tracker.update(wrists_per_person, processed_frame_num)
        motion_tracker.drop_stale(active_person_ids)

        disappearance_alerts = disappearance_tracker.update(
            items_visible=items,
            wrists_per_person=wrists_per_person,
            processed_frame_num=processed_frame_num,
        )
        for alert in disappearance_alerts:
            alert["timestamp"] = time.time()
            print_alert("DISAPPEARANCE", alert)
            dispatch_webhook("DISAPPEARANCE", alert)

        if shelf_tracker is not None:
            shelf_alerts = shelf_tracker.update(wrists_per_person, processed_frame_num, body_kp_per_person)
            for alert in shelf_alerts:
                alert["timestamp"] = time.time()
                event_type = alert.get("event_type", "SUSPICIOUS")
                print_alert(event_type, alert)
                dispatch_webhook(event_type, alert)
            shelf_tracker.drop_stale_persons(active_person_ids)

        if cfg["loitering"].get("enabled", True):
            person_ids_visible = {tid for tid, _ in persons}
            newly_loitering = person_tracker.update(person_ids_visible)
            for tid, dwell_sec in newly_loitering:
                loitering_ids.add(tid)
                details = {"track_id": tid, "dwell_seconds": dwell_sec, "timestamp": time.time()}
                print_alert("LOITERING", details)
                dispatch_webhook("LOITERING", details)

            stale_ids = person_tracker.remove_stale(max_gap_frames=30)
            loitering_ids -= stale_ids

        concealment_alerts = concealment_detector.update(
            wrists_per_person=wrists_per_person,
            bag_boxes=bags,
            buffer_frames=engine.get_buffer_frames(),
        )
        bag_centers = {bid: ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for bid, b in bags}
        for alert in concealment_alerts:
            person_id = alert.get("person_id")
            bag_id = alert.get("bag_id")
            target = bag_centers.get(bag_id)
            if person_id is not None and target is not None:
                alert["motion"] = motion_tracker.summary_for_alert(person_id, target_xy=target)
            if shelf_tracker is not None and person_id is not None:
                recent = shelf_tracker.had_recent_pickup(person_id, processed_frame_num)
                if recent is not None:
                    alert["correlated_pickup"] = recent
            print_alert("CONCEALMENT", alert)
            dispatch_webhook("CONCEALMENT", alert)

        active_concealment_pairs = concealment_detector.get_active_pairs()

        if behavior_extractor is not None and sequence_buffer is not None:
            feature_rows = behavior_extractor.build_frame_features(
                frame_shape=frame.shape,
                processed_frame_num=processed_frame_num,
                persons=persons,
                bags=bags,
                wrists_per_person=wrists_per_person,
                person_tracker=person_tracker if cfg["loitering"].get("enabled", True) else None,
                motion_tracker=motion_tracker,
                shelf_tracker=shelf_tracker,
                disappearance_tracker=disappearance_tracker,
                active_concealment_pairs=active_concealment_pairs,
            )
            updated_track_ids = sequence_buffer.append(feature_rows)
            active_person_ids = {tid for tid, _ in persons}
            behavior_extractor.drop_stale(active_person_ids)
            sequence_buffer.drop_stale(active_person_ids)
            exported = sequence_exporter.export_ready(
                buffer_manager=sequence_buffer,
                updated_track_ids=updated_track_ids,
                video_label=label,
                source_id=str(source),
            )
            if exported:
                print(f"[INFO] Exported {exported} sequence(s) from {label} at frame {processed_frame_num}")

        suspicious_ids = (
            shelf_tracker.get_alert_persons(processed_frame_num, recent_frames=int(3 * engine.effective_fps))
            if shelf_tracker is not None else set()
        )
        annotated = draw_annotations(frame, persons, bags, items, wrists_per_person,
                                     loitering_ids, active_concealment_pairs,
                                     motion_tracker=motion_tracker,
                                     shelf_tracker=shelf_tracker, label=label,
                                     suspicious_person_ids=suspicious_ids)
        if writer is not None:
            writer.write(annotated)
        cv2.imshow("Theft Detection PoC", annotated)

        k = _check_key()
        if k == "q":
            keep_going = False
            break
        if k == "n":
            break

    engine.release()
    concealment_detector.shutdown()
    if writer is not None:
        writer.release()
        print(f"[INFO] Saved: {out_path}")
    return keep_going


def main():
    parser = argparse.ArgumentParser(description="Retail Theft Detection PoC")
    parser.add_argument("--video", default=None,
                        help="Override config source: file path, folder, or 0 for webcam")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--pick-roi", action="store_true",
                        help="Interactive ROI picker for each video. Writes shelves.yaml then exits.")
    parser.add_argument("--export-sequences", action="store_true",
                        help="Export per-person temporal feature sequences for GRU training.")
    parser.add_argument("--sequence-output-dir", default=None,
                        help="Override behavior_model.sequence_output_dir for sequence export.")
    parser.add_argument("--sequence-label", default=None,
                        help="Metadata label stored in exported sequence files.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_source = args.video or cfg["video"]["source"]
    sources = resolve_sources(raw_source)

    if args.pick_roi:
        from roi_picker import run_picker
        video_sources = [s for s in sources if isinstance(s, str)]
        if not video_sources:
            print("[ERR] --pick-roi needs file sources (cannot pick on webcam).")
            return
        return run_picker(video_sources)

    print(f"[INFO] Found {len(sources)} source(s): {[Path(s).name if isinstance(s, str) else s for s in sources]}")
    print(f"[INFO] device={cfg['detection']['device']} | mock_vlm={cfg['vlm']['mock_mode']}")
    print("[INFO] Q=quit  N=skip to next video\n")

    # per-video shelf ROIs (filename -> polygons or None)
    from roi_picker import load_shelves_yaml
    per_video_shelves = load_shelves_yaml("shelves.yaml")

    det_model = YOLO(cfg["detection"]["model"])
    pose_model = YOLO(cfg["detection"]["pose_model"])
    vlm = VLMClient(
        base_url=cfg["vlm"]["base_url"],
        api_key=cfg["vlm"]["api_key"],
        model=cfg["vlm"]["model"],
        mock_mode=cfg["vlm"]["mock_mode"],
        frames_to_send=cfg["vlm"]["frames_to_send"],
    )
    sequence_cfg = cfg.get("behavior_model", {})
    export_sequences = args.export_sequences or sequence_cfg.get("export_sequences", False)
    sequence_exporter = None
    if export_sequences:
        output_dir = args.sequence_output_dir or sequence_cfg.get(
            "sequence_output_dir", "sequence_data/"
        )
        export_label = args.sequence_label or sequence_cfg.get("export_label", "unlabeled")
        sequence_exporter = SequenceExporter(
            output_dir=output_dir,
            sequence_length=sequence_cfg.get("sequence_length", 60),
            stride=sequence_cfg.get("sequence_stride", 15),
            label=export_label,
        )

    for i, source in enumerate(sources):
        print(f"[INFO] Video {i+1}/{len(sources)}: {source}")
        keep_going = process_video(
            source,
            cfg,
            det_model,
            pose_model,
            vlm,
            per_video_shelves=per_video_shelves,
            sequence_exporter=sequence_exporter,
            sequence_cfg=sequence_cfg,
        )
        if not keep_going:
            break

    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
