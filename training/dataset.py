import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_sequence_manifest(manifest_path: str | Path) -> list[dict]:
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
    for row in rows:
        row["label"] = int(row["label"])
        row["sequence_length"] = int(row["sequence_length"])
        row["feature_dim"] = int(row["feature_dim"])
    return rows


class SequenceDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        normalize: bool = False,
        feature_mean: np.ndarray | None = None,
        feature_std: np.ndarray | None = None,
    ):
        self.records = records
        self.normalize = normalize
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        payload = np.load(record["sequence_path"], allow_pickle=False)
        features = payload["features"].astype(np.float32)
        if self.normalize and self.feature_mean is not None and self.feature_std is not None:
            features = (features - self.feature_mean) / np.clip(self.feature_std, 1e-6, None)

        return {
            "features": torch.from_numpy(features),
            "label": torch.tensor(record["label"], dtype=torch.long),
            "track_id": int(record["track_id"]),
            "frame_start": int(record["frame_start"]),
            "frame_end": int(record["frame_end"]),
            "video_label": record["video_label"],
            "source_id": record["source_id"],
        }


def compute_feature_stats(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    sums = None
    sq_sums = None
    total_rows = 0

    for record in records:
        payload = np.load(record["sequence_path"], allow_pickle=False)
        features = payload["features"].astype(np.float32)
        if sums is None:
            sums = features.sum(axis=0)
            sq_sums = np.square(features).sum(axis=0)
        else:
            sums += features.sum(axis=0)
            sq_sums += np.square(features).sum(axis=0)
        total_rows += features.shape[0]

    if sums is None or sq_sums is None or total_rows == 0:
        raise ValueError("Cannot compute stats from an empty record list.")

    mean = sums / total_rows
    variance = np.maximum((sq_sums / total_rows) - np.square(mean), 1e-8)
    std = np.sqrt(variance)
    return mean.astype(np.float32), std.astype(np.float32)
