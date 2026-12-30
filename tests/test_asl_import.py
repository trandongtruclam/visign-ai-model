import unittest

import numpy as np
import pandas as pd

from src.keypoints.asl_import import LANDMARKS, convert, select_clips, split_signers


def recording(frames=20):
    values = np.random.default_rng(0).uniform(0.2, 0.8, (frames, 543, 3))
    values[:, LANDMARKS["left_hand"]] = np.nan
    values[:5, LANDMARKS["right_hand"]] = np.nan
    return values


class AslImportTest(unittest.TestCase):
    def test_convert_layout(self):
        values = recording()
        arrays = convert(values.reshape(-1, 3))
        self.assertEqual({k: v.shape for k, v in arrays.items()},
                         {"pose": (150, 25, 3), "left_hand": (150, 21, 3), "right_hand": (150, 21, 3), "face": (150, 468, 3)})
        pose = values[0, LANDMARKS["pose"]]
        np.testing.assert_allclose(arrays["pose"][0, 11], pose[11], atol=1e-6)  # left shoulder
        np.testing.assert_allclose(arrays["pose"][0, 17], pose[12], atol=1e-6)  # right shoulder
        self.assertFalse(arrays["left_hand"].any())

    def test_missing_hand_is_not_blended(self):
        hand = convert(recording().reshape(-1, 3))["right_hand"]
        seen = hand.any(axis=(1, 2))
        self.assertFalse(seen[0])
        self.assertTrue(seen[-1])
        self.assertGreaterEqual(hand[seen].min(), 0.2 - 1e-6)

    def test_unusable_clips(self):
        self.assertIsNone(convert(recording(4).reshape(-1, 3)))
        values = recording()
        values[:, LANDMARKS["right_hand"]] = np.nan
        self.assertIsNone(convert(values.reshape(-1, 3)))

    def test_selection_is_balanced_and_repeatable(self):
        rows = [{"path": f"{s}{p}{i}", "participant_id": p, "sequence_id": n * 1000 + p * 10 + i, "sign": s}
                for n, s in enumerate("abcd") for p in range(5) for i in range(4 if (s, p) != ("d", 0) else 1)]
        table = pd.DataFrame(rows)
        clips = select_clips(table, 3, 2, 42)
        self.assertEqual(set(clips["sign"]), set("abc"))  # one signer recorded "d" only once
        self.assertTrue((clips.groupby(["sign", "participant_id"]).size() == 2).all())
        self.assertTrue(clips.equals(select_clips(table.sample(frac=1, random_state=1), 3, 2, 42)))

    def test_signers_do_not_overlap(self):
        parts = split_signers(range(21), 3, 3, 42)
        self.assertEqual(sorted(parts), list(range(21)))
        self.assertEqual([list(parts.values()).count(p) for p in ("train", "val", "test")], [15, 3, 3])


if __name__ == "__main__":
    unittest.main()
