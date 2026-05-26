import argparse
import csv
from pathlib import Path

import numpy as np


def infer_binary_label(payload, positive_label: str) -> int:
    raw_label = str(payload["label"].item())
    return 1 if raw_label == positive_label else 0


def collect_records(sequence_dir: Path, positive_label: str) -> list[dict]:
    records = []
    for path in sorted(sequence_dir.rglob("*.npz")):
        payload = np.load(path, allow_pickle=False)
        features = payload["features"]
        records.append(
            {
                "sequence_path": str(path.resolve()),
                "label": infer_binary_label(payload, positive_label),
                "raw_label": str(payload["label"].item()),
                "track_id": int(payload["track_id"]),
                "video_label": str(payload["video_label"].item()),
                "source_id": str(payload["source_id"].item()),
                "frame_start": int(payload["frame_start"]),
                "frame_end": int(payload["frame_end"]),
                "sequence_length": int(features.shape[0]),
                "feature_dim": int(features.shape[1]),
            }
        )
    return records


def write_manifest(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence_path",
        "label",
        "raw_label",
        "track_id",
        "video_label",
        "source_id",
        "frame_start",
        "frame_end",
        "sequence_length",
        "feature_dim",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a CSV manifest from exported sequence .npz files.")
    parser.add_argument("--sequence-dir", default="sequence_data/", help="Root directory containing exported .npz sequences.")
    parser.add_argument("--output", default="data/manifests/sequence_manifest.csv", help="Output CSV path.")
    parser.add_argument("--positive-label", default="suspicious", help="Export label that should map to binary class 1.")
    args = parser.parse_args()

    records = collect_records(Path(args.sequence_dir), args.positive_label)
    write_manifest(records, Path(args.output))
    print(f"[INFO] Wrote {len(records)} record(s) to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
