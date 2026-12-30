"""Tiny synthetic keypoint dataset for pipeline smoke runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


LABELS = ("syn_a", "syn_b", "syn_c", "syn_d")
SOURCES_PER_LABEL = 3
FRAMES = 150


def _clip(label_idx: int, source_idx: int, seed: int) -> dict:
    rng = np.random.default_rng(seed + label_idx * 17 + source_idx)
    pose = rng.normal(0.5, 0.02, size=(FRAMES, 25, 3)).astype(np.float32)
    left = rng.normal(0.4, 0.02, size=(FRAMES, 21, 3)).astype(np.float32)
    right = rng.normal(0.6, 0.02, size=(FRAMES, 21, 3)).astype(np.float32)
    face = rng.normal(0.5, 0.01, size=(FRAMES, 468, 3)).astype(np.float32)
    # Class signal lives in the right hand so the trainer has something to fit.
    right[..., 0] += 0.08 * label_idx
    pose[:, 11, :2] = (0.4, 0.4)
    pose[:, 12, :2] = (0.6, 0.4)
    return {
        "pose": np.clip(pose, 0.0, 1.0),
        "left_hand": np.clip(left, 0.0, 1.0),
        "right_hand": np.clip(right, 0.0, 1.0),
        "face": np.clip(face, 0.0, 1.0),
    }


def write_synthetic_keypoints(root: Path, seed: int = 42) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for label_idx, label in enumerate(LABELS):
        label_dir = root / label
        label_dir.mkdir(parents=True, exist_ok=True)
        for source_idx in range(SOURCES_PER_LABEL):
            payload = _clip(label_idx, source_idx, seed)
            np.savez(label_dir / f"src{source_idx}.npz", **payload)
    return root
