import tempfile
import unittest
from pathlib import Path

import numpy as np

from mlops.data_check import check_dataset
from mlops.synthetic import write_synthetic_keypoints


class DataCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = write_synthetic_keypoints(Path(self._tmp.name) / "data")
        self.clip = self.root / "syn_a" / "src0.npz"

    def _rewrite(self, **changes) -> None:
        with np.load(self.clip) as payload:
            arrays = {key: payload[key] for key in payload.files}
        arrays.update(changes)
        np.savez(self.clip, **arrays)

    def _assert_error(self, text: str) -> None:
        report = check_dataset(self.root)
        self.assertFalse(report["passed"])
        self.assertTrue(any(text in error for error in report["errors"]), report["errors"])

    def test_clean_dataset_passes(self) -> None:
        report = check_dataset(self.root)
        self.assertTrue(report["passed"], report["errors"])
        self.assertEqual((report["samples"], report["classes"]), (12, 4))

    def test_hash_follows_content_not_only_size(self) -> None:
        before = check_dataset(self.root)["content_hash"]
        self._rewrite(pose=np.full((150, 25, 3), 0.25, dtype=np.float32))
        self.assertNotEqual(before, check_dataset(self.root)["content_hash"])

    def test_corrupt_file(self) -> None:
        self.clip.write_bytes(b"not a zip")
        self._assert_error("unreadable")

    def test_nan_values(self) -> None:
        self._rewrite(pose=np.full((150, 25, 3), np.nan, dtype=np.float32))
        self._assert_error("NaN")

    def test_wrong_shape(self) -> None:
        self._rewrite(left_hand=np.ones((150, 20, 3), dtype=np.float32))
        self._assert_error("left_hand has shape")

    def test_no_hands(self) -> None:
        empty = np.zeros((150, 21, 3), dtype=np.float32)
        self._rewrite(left_hand=empty, right_hand=empty)
        self._assert_error("no hand detected")

    def test_duplicate_clip(self) -> None:
        (self.root / "syn_b" / "copy.npz").write_bytes(self.clip.read_bytes())
        self._assert_error("duplicate content")


    def test_reencoded_clip(self) -> None:
        with np.load(self.clip) as payload:
            arrays = {key: payload[key] + 0.0005 for key in payload.files}
        np.savez(self.root / "syn_a" / "again.npz", **arrays)
        self._assert_error("same recording saved twice")


if __name__ == "__main__":
    unittest.main()
