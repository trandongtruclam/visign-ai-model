"""Validate a keypoint dataset before training and describe it in one JSON report."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# Trailing shape of every array written by src/keypoints/keypoints_extractor.py.
EXPECTED = {"pose": (25, 3), "left_hand": (21, 3), "right_hand": (21, 3), "face": (468, 3)}
MIN_FRAMES = 10
LOW_HAND_PRESENCE = 0.2
# Mean pose difference below which two clips are the same recording saved twice. In keypoints-v1 the
# re-encoded copies sit at 0.0010 or less and the closest distinct clips at 0.0062.
NEAR_DUPLICATE = 0.003


def file_digests(root: Path) -> Dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.npz"))
    }


def near_duplicates(poses: Dict[str, np.ndarray]) -> List[Tuple[str, str]]:
    """Pairs of clips that show the same recording. Re-encoding changes the bytes, so hashes miss them."""
    by_shape = defaultdict(list)
    for name in sorted(poses):
        by_shape[poses[name].shape].append(name)
    pairs = []
    for names in by_shape.values():
        stack = np.stack([poses[name][..., :2] for name in names]).astype(np.float32)
        # Averaging over time first can only shrink the difference, so this rules pairs out safely and
        # leaves few to compare frame by frame.
        average = stack.mean(axis=1).reshape(len(names), -1)
        for i in range(len(names) - 1):
            maybe = i + 1 + np.flatnonzero(np.abs(average[i + 1 :] - average[i]).mean(axis=1) < NEAR_DUPLICATE + 1e-5)
            pairs.extend((names[i], names[j]) for j in maybe if np.abs(stack[j] - stack[i]).mean() < NEAR_DUPLICATE)
    return pairs


def _problem(arrays: Dict[str, np.ndarray]) -> str:
    missing = [key for key in EXPECTED if key not in arrays]
    if missing:
        return f"missing arrays {missing}"
    for key, tail in EXPECTED.items():
        if arrays[key].ndim != 3 or arrays[key].shape[1:] != tail:
            return f"{key} has shape {arrays[key].shape}, expected (frames, {tail[0]}, {tail[1]})"
        if not np.isfinite(arrays[key]).all():
            return f"{key} contains NaN or Inf"
    frames = {arrays[key].shape[0] for key in EXPECTED}
    if len(frames) != 1 or min(frames) < MIN_FRAMES:
        return f"invalid frame counts {sorted(frames)}"
    if not (np.any(arrays["left_hand"]) or np.any(arrays["right_hand"])):
        return "no hand detected in any frame"
    return ""


def check_dataset(root: Path) -> Dict[str, Any]:
    errors: List[str] = []
    low_hands: List[str] = []
    presence: List[float] = []
    classes: Counter = Counter()
    poses: Dict[str, np.ndarray] = {}
    digests = file_digests(root)

    for name in digests:
        parts = name.split("/")
        if len(parts) != 2:
            errors.append(f"{name}: expected <label>/<source>.npz")
            continue
        classes[parts[0]] += 1
        try:
            with np.load(root / name) as payload:
                arrays = {key: payload[key] for key in payload.files}
        except Exception as exc:  # noqa: BLE001 - any unreadable file is a data error
            errors.append(f"{name}: unreadable ({type(exc).__name__})")
            continue
        problem = _problem(arrays)
        if problem:
            errors.append(f"{name}: {problem}")
            continue
        poses[name] = arrays["pose"]
        hands = np.any(arrays["left_hand"], axis=(1, 2)) | np.any(arrays["right_hand"], axis=(1, 2))
        ratio = float(hands.mean())
        presence.append(ratio)
        if ratio < LOW_HAND_PRESENCE:
            low_hands.append(name)

    # The same clip under two sources can end up in both train and test.
    by_digest = defaultdict(list)
    for name, digest in digests.items():
        by_digest[digest].append(name)
    errors.extend(f"duplicate content: {names}" for names in by_digest.values() if len(names) > 1)
    errors.extend(
        f"same recording saved twice: {[a, b]}" for a, b in near_duplicates(poses) if digests[a] != digests[b]
    )

    singletons = sorted(label for label, count in classes.items() if count == 1)
    if not digests:
        errors.append("dataset has no .npz files")
    elif len(singletons) == len(classes):
        errors.append("every class has one source, so no test split is possible")

    warnings = []
    if singletons:
        warnings.append(f"{len(singletons)} of {len(classes)} classes have one source and cannot be evaluated")
    if low_hands:
        warnings.append(f"hands visible in under {LOW_HAND_PRESENCE:.0%} of frames: {low_hands}")

    manifest = "".join(f"{digest}  {name}\n" for name, digest in digests.items())
    return {
        "passed": not errors,
        "content_hash": hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
        "samples": len(digests),
        "classes": len(classes),
        "evaluable_classes": len(classes) - len(singletons),
        "mean_hand_presence": round(float(np.mean(presence)), 4) if presence else None,
        "errors": errors,
        "warnings": warnings,
        "samples_per_class": dict(sorted(classes.items())),
    }


def write_report(report: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
