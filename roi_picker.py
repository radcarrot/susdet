"""
Interactive ROI picker.

Opens the first frame of each video in `input/`, lets the user click
shelf polygon corners. Saves results to `shelves.yaml` keyed by video
filename.

Keys (in OpenCV window):
  Left click  add point to current polygon
  C           close current polygon, start a new one
  U           undo last point
  R           reset all polygons for this video
  S           save + proceed to next video
  X           skip this video (mark as no-ROI / moving camera)
  Q           quit picker entirely
"""
import sys
from pathlib import Path

import cv2
import yaml


HELP_LINES = [
    "L-click: add point  |  C: close polygon  |  U: undo  |  R: reset",
    "S: save & next  |  X: skip (no ROI, e.g. moving camera)  |  Q: quit",
]


class _ROIPickerState:
    def __init__(self):
        self.polygons = []           # list of completed polygons
        self.current = []            # in-progress polygon points
        self.dirty = True            # need redraw
        self.action = None           # set by key handler: "save" | "skip" | "quit"


def _mouse_cb(event, x, y, flags, state: _ROIPickerState):
    if event == cv2.EVENT_LBUTTONDOWN:
        state.current.append([int(x), int(y)])
        state.dirty = True


def _draw(frame, state: _ROIPickerState, video_name: str):
    canvas = frame.copy()
    # completed polygons in green
    for poly in state.polygons:
        if len(poly) >= 3:
            import numpy as np
            cv2.polylines(canvas, [np.array(poly, dtype=int)], True, (0, 255, 0), 2)
        for p in poly:
            cv2.circle(canvas, tuple(p), 4, (0, 255, 0), -1)
    # current polygon in yellow
    for i, p in enumerate(state.current):
        cv2.circle(canvas, tuple(p), 5, (0, 255, 255), -1)
        if i > 0:
            cv2.line(canvas, tuple(state.current[i - 1]), tuple(p), (0, 255, 255), 2)

    # header
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(canvas, f"ROI picker: {video_name}  |  polygons saved: {len(state.polygons)}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(canvas, HELP_LINES[0], (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(canvas, HELP_LINES[1], (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return canvas


def _grab_preview_frame(video_path: str):
    """Read a frame ~10% into the video (skip black intros)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = max(0, int(total * 0.1))
    if target > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def pick_for_video(video_path: str) -> tuple:
    """
    Returns (action, polygons):
      action: "save" | "skip" | "quit"
      polygons: list of polygons (only valid if action == "save")
    """
    frame = _grab_preview_frame(video_path)
    if frame is None:
        print(f"[WARN] Cannot read preview frame from {video_path}; skipping.")
        return "skip", []

    state = _ROIPickerState()
    win = "ROI Picker"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _mouse_cb, state)

    name = Path(video_path).name
    while True:
        if state.dirty:
            cv2.imshow(win, _draw(frame, state, name))
            state.dirty = False
        key = cv2.waitKey(20) & 0xFF
        if key == 255:
            continue
        ch = chr(key).lower() if key < 128 else ""

        if ch == "c":
            if len(state.current) >= 3:
                state.polygons.append(state.current)
                state.current = []
                state.dirty = True
            else:
                print("[!] Need >= 3 points to close polygon.")
        elif ch == "u":
            if state.current:
                state.current.pop()
                state.dirty = True
        elif ch == "r":
            state.polygons.clear()
            state.current.clear()
            state.dirty = True
        elif ch == "s":
            # auto-close pending polygon if it has enough points
            if len(state.current) >= 3:
                state.polygons.append(state.current)
                state.current = []
            cv2.destroyWindow(win)
            return "save", state.polygons
        elif ch == "x":
            cv2.destroyWindow(win)
            return "skip", []
        elif ch == "q":
            cv2.destroyWindow(win)
            return "quit", []


def load_shelves_yaml(path: str = "shelves.yaml") -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def save_shelves_yaml(data: dict, path: str = "shelves.yaml") -> None:
    header = (
        "# Per-video shelf ROIs — populated by `python main.py --pick-roi`\n"
        "# null = no ROI tracking (moving camera or no shelves visible)\n\n"
    )
    with Path(path).open("w") as f:
        f.write(header)
        yaml.safe_dump(data, f, default_flow_style=None, sort_keys=True)


def run_picker(video_paths: list, shelves_path: str = "shelves.yaml") -> int:
    """Top-level interactive loop over a list of video paths."""
    data = load_shelves_yaml(shelves_path)
    print(f"[INFO] ROI picker — {len(video_paths)} video(s)")
    print(f"[INFO] Current shelves.yaml has entries for: {sorted(data.keys()) or '(none)'}")
    print("[INFO] Window controls — see header overlay. Press Q anytime to quit.\n")

    for i, vp in enumerate(video_paths):
        name = Path(vp).name
        existing = data.get(name)
        if existing is not None:
            print(f"[{i+1}/{len(video_paths)}] {name} — already has {len(existing)} polygon(s); "
                  f"opening to revise (S to keep, R to reset, X for no-ROI).")
        else:
            print(f"[{i+1}/{len(video_paths)}] {name}")

        action, polys = pick_for_video(vp)
        if action == "quit":
            print("[INFO] Quit requested.")
            break
        if action == "skip":
            data[name] = None
            print(f"  -> marked '{name}' as no-ROI (null)")
        elif action == "save":
            if polys:
                data[name] = polys
                print(f"  -> saved {len(polys)} polygon(s) for '{name}'")
            else:
                data[name] = None
                print(f"  -> no polygons drawn; marked '{name}' as no-ROI")

        save_shelves_yaml(data, shelves_path)
        print(f"  -> {shelves_path} updated\n")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python roi_picker.py <video_or_folder> [<video2> ...]")
        sys.exit(1)
    paths = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(str(f) for f in p.iterdir() if f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}))
        elif p.is_file():
            paths.append(str(p))
    sys.exit(run_picker(paths))
