"""Nearest-clip baseline on the same folds as mlops.crossval, with nothing to train.

    python -m mlops.template_baseline --out reports/crossval/template-s42.json

A test clip gets the sign of the closest training clip under dynamic time warping. Only pose and hand
coordinates are compared: the face block carries most of the feature values but little of the sign.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mlops.crossval import distinct_clips, fold_splits, score
from mlops.pipeline import ROOT

FRAMES = 40
POSE_AND_HANDS = 50 + 42 + 42  # leading columns written by preprocess_sample


def load_clip(path: Path) -> np.ndarray:
    from src.train.preprocess_pipeline import preprocess_sample

    features = preprocess_sample(path, add_velocity=False)
    seen = np.flatnonzero(features[:, -2:].any(axis=1))  # drop the frames before and after signing
    features = features[seen[0] : seen[-1] + 1, :POSE_AND_HANDS]
    return features[np.linspace(0, len(features) - 1, FRAMES).round().astype(int)]


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    cost = np.linalg.norm(a[:, None] - b[None], axis=-1)
    total = np.full((len(a) + 1, len(b) + 1), np.inf)
    total[0, 0] = 0.0
    for i in range(len(a)):
        for j in range(len(b)):
            total[i + 1, j + 1] = cost[i, j] + min(total[i, j], total[i, j + 1], total[i + 1, j])
    return float(total[-1, -1])


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops.template_baseline")
    parser.add_argument("--data-dir", default=str(ROOT / "dataset" / "keypoints"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sources, dropped = distinct_clips(Path(args.data_dir))
    clips = {
        f"{label}/{stem}": load_clip(Path(args.data_dir) / label / f"{stem}.npz")
        for label, stems in sources.items()
        for stem in stems
    }

    names = sorted(clips)
    distance = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            distance[a, b] = distance[b, a] = dtw(clips[a], clips[b])

    rows = []
    for fold, assignment in enumerate(fold_splits(sources, args.folds, args.seed)):
        train = [name for name, part in assignment.items() if part == "train"]
        for name in (name for name, part in assignment.items() if part == "test"):
            nearest = list(dict.fromkeys(t.rsplit("/", 1)[0] for t in sorted(train, key=lambda t: distance[name, t])))
            rows.append({"fold": fold, "source": name, "label": name.rsplit("/", 1)[0],
                         "predicted": nearest[0], "top3": nearest[:3]})

    result = {"method": "1-nearest clip, DTW on pose and hands", "seed": args.seed, "dropped_copies": dropped,
              "metrics": score(rows, sorted(sources)), "predictions": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
