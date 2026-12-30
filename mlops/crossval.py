"""Source-level cross-validation on the signs that have more than one clip.

Every clip is tested exactly once, by a model that never saw it or any copy of it:

    python -m mlops.crossval --out work/cv-s42

Copies of the same recording are dropped first, otherwise a copy of the test clip sits in train.

There is no validation split. Each sign has two or three clips, so holding one out to pick an epoch
would leave a single clip to learn from. The epoch count is fixed up front instead.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from mlops.data_check import check_dataset, near_duplicates
from mlops.gate import THRESHOLDS
from mlops.pipeline import ROOT, _git_commit, _library_versions, _run


def distinct_clips(data_dir: Path) -> Tuple[Dict[str, List[str]], List[str]]:
    """Return the clips of every sign that has at least two distinct recordings, and the dropped copies."""
    poses = {}
    for path in sorted(data_dir.glob("*/*.npz")):
        with np.load(path) as payload:
            poses[f"{path.parent.name}/{path.stem}"] = payload["pose"]
    dropped = sorted({copy for _, copy in near_duplicates(poses)})
    sources: Dict[str, List[str]] = {}
    for name in sorted(set(poses) - set(dropped)):
        label, clip = name.rsplit("/", 1)
        sources.setdefault(label, []).append(clip)
    return {label: clips for label, clips in sources.items() if len(clips) >= 2}, dropped


def fold_splits(sources: Dict[str, List[str]], folds: int, seed: int) -> List[Dict[str, str]]:
    """Return one {"<label>/<source>": "train" | "test"} mapping per fold."""
    rng = random.Random(seed)
    order = {label: rng.sample(sorted(sources[label]), len(sources[label])) for label in sorted(sources)}
    too_many = [label for label, clips in order.items() if not 2 <= len(clips) <= folds]
    if too_many:
        raise ValueError(f"every sign needs 2 to {folds} clips, got {too_many[:3]}")
    return [
        {
            f"{label}/{clip}": "test" if position == fold else "train"
            for label, clips in order.items()
            for position, clip in enumerate(clips)
        }
        for fold in range(folds)
    ]


def score(rows: List[Dict[str, Any]], labels: List[str], seed: int = 0) -> Dict[str, Any]:
    from sklearn.metrics import f1_score

    truth = np.array([row["label"] for row in rows])
    guess = np.array([row["predicted"] for row in rows])

    def macro(index: np.ndarray) -> float:
        return float(f1_score(truth[index], guess[index], labels=labels, average="macro", zero_division=0))

    rng = np.random.default_rng(seed)
    draws = [float((truth == guess)[rng.integers(0, len(rows), len(rows))].mean()) for _ in range(5000)]
    everything = np.arange(len(rows))
    return {
        "clips": len(rows),
        "correct": int((truth == guess).sum()),
        "top1_acc": float((truth == guess).mean()),
        "top1_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "top3_acc": float(np.mean([row["label"] in row["top3"] for row in rows])),
        "macro_f1": macro(everything),
        "chance": 1 / len(labels),
    }


def _predict(checkpoint: Path, index_csv: Path, feature_dir: Path, fold: int) -> List[Dict[str, Any]]:
    import torch

    from src.eval.evaluate import build_eval_samples, load_model
    from src.train.modeling import SignSequenceDataset

    model, label2idx, _ = load_model(checkpoint, torch.device("cpu"))
    names = {index: label for label, index in label2idx.items()}
    rows = []
    with torch.inference_mode():
        samples = build_eval_samples(index_csv, feature_dir, "test", label2idx)
        for sample, item in zip(samples, SignSequenceDataset(samples)):
            probs = model(item["inputs"][None], item["mask"][None])[0].softmax(-1)[0]
            top = [names[int(i)] for i in probs.topk(3).indices]
            rows.append(
                {
                    "fold": fold,
                    "source": sample.source_video,
                    "label": names[sample.label_idx],
                    "predicted": top[0],
                    "top3": top,
                    "confidence": round(float(probs.max()), 4),
                }
            )
    return rows


def run(args: argparse.Namespace) -> Dict[str, Any]:
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    data = out / "keypoints"
    sources, dropped = distinct_clips(Path(args.data_dir))
    for label, clips in sources.items():
        (data / label).mkdir(parents=True)
        for clip in clips:
            shutil.copy2(Path(args.data_dir) / label / f"{clip}.npz", data / label)
    report = check_dataset(data)
    if not report["passed"]:
        raise RuntimeError(f"dataset rejected: {report['errors']}")

    rows: List[Dict[str, Any]] = []
    py = sys.executable
    for fold, assignment in enumerate(fold_splits(sources, args.folds, args.seed)):
        work = out / f"fold{fold}"
        work.mkdir()
        splits, index, features = work / "splits.json", work / "index.csv", work / "features"
        splits.write_text(json.dumps({"seed": args.seed, "sources": assignment}, ensure_ascii=False, indent=2), encoding="utf-8")
        _run([py, "src/keypoints/augment.py", str(data), str(work / "augmented"), "--n", str(args.n_augment),
              "--splits", str(splits), "--mirror-prob", "0.5", "--time-warp-prob", "0.7"], ROOT)
        _run([py, "src/train/preprocess_pipeline.py", "--data-dir", str(work / "augmented"), "--index-csv", str(index),
              "--feature-dir", str(features), "--splits-json", str(splits), "--strict"], ROOT)
        _run([py, "src/train/modeling.py", "--index-csv", str(index), "--feature-dir", str(features),
              "--output-dir", str(work), "--epochs", str(args.epochs), "--batch-size", "32", "--lr", "0.001",
              "--seed", str(args.seed), "--use-class-weights", "--label-smoothing", "0.05", "--device", "cpu"], ROOT)
        rows += _predict(work / "best_model.pt", index, features, fold)
        shutil.rmtree(work / "augmented")
        shutil.rmtree(features)

    result = {
        "protocol": f"{args.folds}-fold by source clip, no validation split, last epoch",
        "commit": _git_commit(),
        "dataset_hash": report["content_hash"],
        "signs": len(sources),
        "dropped_copies": dropped,
        "seed": args.seed,
        "hyperparameters": {"epochs": args.epochs, "n_augment": args.n_augment, "batch_size": 32, "lr": 0.001},
        "library_versions": _library_versions(),
        "min_macro_f1": args.min_macro_f1,
        "metrics": score(rows, sorted(sources)),
        "predictions": rows,
    }
    result["passed"] = result["metrics"]["macro_f1"] >= args.min_macro_f1
    (out / "crossval.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m mlops.crossval")
    parser.add_argument("--data-dir", default=str(ROOT / "dataset" / "keypoints"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-augment", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-macro-f1", type=float, default=THRESHOLDS["min_macro_f1"])
    result = run(parser.parse_args())
    print(json.dumps({"passed": result["passed"], **result["metrics"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
