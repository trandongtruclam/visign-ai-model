"""Build a keypoint dataset from Google's Isolated Sign Language Recognition corpus.

    python -m src.keypoints.asl_import --raw work/asl-raw --out work/asl/keypoints --splits work/asl/splits.json

The corpus is American Sign Language, so a model trained on it says nothing about Vietnamese signs. It is
here because it has 21 signers: train, val and test can hold different people, which our own clips cannot.

Landmarks: Deaf Professional Arts Network and Georgia Institute of Technology, CC BY 4.0,
https://www.kaggle.com/competitions/asl-signs. Accept the competition rules before downloading.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.keypoints.augment import _hand_present_mask, _resample_xy

URL = "https://www.kaggle.com/api/v1/competitions/data/download-all/asl-signs"
TARGET_FRAMES = 150
MIN_FRAMES = 5  # a quarter of the corpus is under 10 frames, so a higher limit would skew it
# Row order inside every frame of the parquet files.
LANDMARKS = {"face": slice(0, 468), "left_hand": slice(468, 489), "pose": slice(489, 522), "right_hand": slice(522, 543)}
# Same order as UPPER_BODY_INDEXES in keypoints_extractor.py, which cannot be imported without MediaPipe.
UPPER_BODY = [*range(11), 11, 13, 15, 17, 19, 21, 12, 14, 16, 18, 20, 22, 23, 24]


def select_clips(table: pd.DataFrame, signs: int, per_signer: int, seed: int) -> pd.DataFrame:
    """Pick random signs that every signer recorded often enough, then the same number of clips from each."""
    counts = table.groupby(["sign", "participant_id"]).size().unstack(fill_value=0)
    eligible = sorted(counts.index[(counts >= per_signer).all(axis=1)])
    if len(eligible) < signs:
        raise ValueError(f"only {len(eligible)} signs have {per_signer} clips from every signer")
    chosen = random.Random(seed).sample(eligible, signs)
    table = table[table["sign"].isin(chosen)].sort_values("sequence_id")
    return table.groupby(["sign", "participant_id"]).sample(n=per_signer, random_state=seed).reset_index(drop=True)


def split_signers(signers, n_val: int, n_test: int, seed: int) -> Dict[int, str]:
    order = random.Random(seed).sample(sorted(signers), len(signers))
    held_out = n_val + n_test
    if held_out >= len(order):
        raise ValueError("no signer left for training")
    return {s: "test" if i < n_test else "val" if i < held_out else "train" for i, s in enumerate(order)}


def convert(values: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    """Turn (frames * 543, 3) landmarks into our arrays, or None when the clip is unusable."""
    frames = np.nan_to_num(values.reshape(-1, 543, 3).astype(np.float32))
    frames = frames[np.any(frames[:, LANDMARKS["pose"]], axis=(1, 2))]  # nothing to centre on without a body
    if len(frames) < MIN_FRAMES:
        return None
    source = np.arange(len(frames))
    target = np.linspace(0, len(frames) - 1, TARGET_FRAMES)
    arrays = {}
    for name, rows in LANDMARKS.items():
        part = frames[:, rows]
        arrays[name] = _resample_xy(part, target, source)
        if name.endswith("hand"):  # do not blend a visible hand with the zeros of a missing one
            nearest = _hand_present_mask(part)[target.round().astype(int)] > 0
            arrays[name] = _resample_xy(_fill_gaps(part), target, source)
            arrays[name][~nearest] = 0.0
    if not (arrays["left_hand"].any() or arrays["right_hand"].any()):
        return None
    arrays["pose"] = arrays["pose"][:, UPPER_BODY]
    return arrays


def _fill_gaps(hand: np.ndarray) -> np.ndarray:
    seen = np.flatnonzero(_hand_present_mask(hand))
    if not len(seen):
        return hand
    return _resample_xy(hand[seen], np.arange(len(hand)), seen)


def _session():
    import requests

    session = requests.Session()  # drops the credentials when Kaggle redirects to its storage host
    folder = Path.home() / ".kaggle"
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token and (folder / "access_token").exists():
        token = (folder / "access_token").read_text(encoding="utf-8").strip()
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    else:
        login = json.loads((folder / "kaggle.json").read_text(encoding="utf-8"))
        session.auth = (login["username"], login["key"])
    return session


class Bundle(io.RawIOBase):
    """The 40 GB competition archive, read in place.

    Kaggle stops answering after about 500 single-file downloads. The archive takes one request, and the
    storage host it redirects to serves byte ranges, so only the wanted files are transferred.
    """

    def __init__(self, session):
        import requests

        self.kaggle, self.storage = session, requests.Session()
        self.lock, self.url, self.position = threading.Lock(), "", 0
        self._sign("")
        self.size = int(self._get("bytes=0-0").headers["Content-Range"].rsplit("/", 1)[1])
        with zipfile.ZipFile(self) as archive:
            self.entries = {entry.filename: entry for entry in archive.infolist()}

    def _sign(self, expired: str) -> None:
        with self.lock:
            if self.url != expired:  # another thread already renewed it
                return
            for _ in range(20):
                response = self.kaggle.get(URL, timeout=60, allow_redirects=False)
                if response.status_code != 429:
                    break
                time.sleep(int(response.headers.get("Retry-After", 30)) + 1)
            if response.status_code != 302:
                raise PermissionError(f"Kaggle answered {response.status_code}: {response.text[:200]}")
            self.url = response.headers["Location"]

    def _get(self, span: str):
        for attempt in range(6):
            url = self.url
            try:
                response = self.storage.get(url, headers={"Range": span}, timeout=120)
            except OSError:  # requests' own errors are OSErrors
                time.sleep(2**attempt)
                continue
            if response.status_code == 206:
                return response
            if response.status_code in (400, 401, 403):  # the signed link ran out
                self._sign(url)
            else:
                time.sleep(2**attempt)
        raise OSError(f"could not read {span} of the archive")

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.size, self.position + size)
        if end <= self.position:
            return b""
        body = self._get(f"bytes={self.position}-{end - 1}").content
        self.position = end
        return body

    def extract(self, name: str) -> bytes:
        entry = self.entries[name]
        spare = 30 + 2 * len(name) + 512  # the local header repeats the name and adds a few extra fields
        start = entry.header_offset
        body = self._get(f"bytes={start}-{min(self.size, start + spare + entry.compress_size) - 1}").content
        begin = 30 + int.from_bytes(body[26:28], "little") + int.from_bytes(body[28:30], "little")
        data = body[begin : begin + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != entry.CRC:
            raise OSError(f"{name} is damaged")
        return data


def download(bundle: Bundle, name: str, raw: Path) -> Path:
    path = raw / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(bundle.extract(name))
        partial.replace(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m src.keypoints.asl_import")
    parser.add_argument("--raw", required=True, help="download cache")
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--signs", type=int, default=20)
    parser.add_argument("--per-signer", type=int, default=8)
    parser.add_argument("--val-signers", type=int, default=3)
    parser.add_argument("--test-signers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    bundle = Bundle(_session())
    table = pd.read_csv(download(bundle, "train.csv", raw))
    clips = select_clips(table, args.signs, args.per_signer, args.seed)
    parts = split_signers(clips["participant_id"].unique().tolist(), args.val_signers, args.test_signers, args.seed)
    print(f"{len(clips)} clips, {clips['sign'].nunique()} signs, {len(parts)} signers", flush=True)

    sources, skipped = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        paths = pool.map(lambda name: download(bundle, name, raw), clips["path"])
        for done, (clip, path) in enumerate(zip(clips.itertuples(), paths), 1):
            arrays = convert(pd.read_parquet(path, columns=["x", "y", "z"]).to_numpy())
            name = f"{clip.sign}/p{clip.participant_id}_{clip.sequence_id}"
            if arrays is None:
                skipped.append(name)
            else:
                (out / clip.sign).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / f"{name}.npz", **arrays)
                sources[name] = parts[clip.participant_id]
            if done % 200 == 0:
                print(f"{done}/{len(clips)}", flush=True)

    payload = {"seed": args.seed, "signers": {str(s): part for s, part in sorted(parts.items())},
               "skipped": skipped, "sources": dict(sorted(sources.items()))}
    Path(args.splits).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(sources)} clips, skipped {len(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
