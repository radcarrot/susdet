from pathlib import Path

import numpy as np

from scripts.build_sequence_manifest import collect_records
from training.dataset import load_sequence_manifest


def test_build_sequence_manifest_collects_npz(tmp_path):
    seq_dir = tmp_path / "sequences"
    seq_dir.mkdir()
    np.savez_compressed(
        seq_dir / "sample_a.npz",
        features=np.zeros((60, 30), dtype=np.float32),
        feature_names=np.array(["f0"] * 30),
        track_id=np.int32(4),
        video_label=np.array("Shoplifting001_x264.mp4"),
        source_id=np.array("D:/dataset/shoplifting/sample.mp4"),
        frame_start=np.int32(10),
        frame_end=np.int32(69),
        label=np.array("suspicious"),
    )
    np.savez_compressed(
        seq_dir / "sample_b.npz",
        features=np.zeros((60, 30), dtype=np.float32),
        feature_names=np.array(["f0"] * 30),
        track_id=np.int32(8),
        video_label=np.array("Shoplifting002_x264.mp4"),
        source_id=np.array("D:/dataset/shoplifting/sample2.mp4"),
        frame_start=np.int32(70),
        frame_end=np.int32(129),
        label=np.array("normal"),
    )

    records = collect_records(Path(seq_dir), positive_label="suspicious")
    assert len(records) == 2
    assert records[0]["feature_dim"] == 30
    assert records[0]["sequence_length"] == 60
    assert {record["label"] for record in records} == {0, 1}


def test_load_sequence_manifest_casts_numeric_fields(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sequence_path,label,raw_label,track_id,video_label,source_id,frame_start,frame_end,sequence_length,feature_dim\n"
        "D:/a.npz,1,suspicious,7,v1,s1,0,59,60,30\n",
        encoding="utf-8",
    )
    rows = load_sequence_manifest(manifest)
    assert rows[0]["label"] == 1
    assert rows[0]["sequence_length"] == 60
    assert rows[0]["feature_dim"] == 30
